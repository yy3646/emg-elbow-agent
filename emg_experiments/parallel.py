"""Fixed-wave dispatch and durable coordinator ownership."""

import math
import signal
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .config import is_amount
from .evidence import RunEvidence, RunSlot, digest, exclusive_directory, index_runs, now, read_json, write_json
from .runner import _account, _budget_state

CONCURRENCY = (1, 2, 4)
DRAIN_REQUEST = "drain.request"
DISPATCHES = "parallel_dispatches.json"
MEMORY_PRESSURE = "memory_pressure.json"
TERMINAL = {"succeeded", "failed", "timeout", "interrupted"}


def fixed_waves(slots: list[RunSlot]) -> list[list[RunSlot]]:
    models = {slot.model_id for slot in slots}
    if (len(slots) != 36 or len(models) != 2 or len({slot.run_id for slot in slots}) != 36
            or [slot.order for slot in slots] != list(range(1, 37))):
        raise ValueError("Expected the 36 ranked slots for two qualified models")
    waves = [slots[index:index + 4] for index in range(0, len(slots), 4)]
    for wave in waves:
        for first, second in (wave[:2], wave[2:]):
            if (first.model_id == second.model_id or (first.condition, first.repetition, first.seed)
                    != (second.condition, second.repetition, second.seed)):
                raise ValueError("Frozen ranks must give adjacent matched model pairs")
        if sum(slot.condition.endswith("3") for slot in wave) > 2:
            raise ValueError("A fixed wave contains more than two Docker-capable slots")
    return waves


@contextmanager
def _admission_lock(output):
    deadline = time.monotonic() + 5
    while True:
        lock = exclusive_directory(output / ".admission")
        try:
            lock.__enter__()
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
        else:
            break
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def request_drain(output: Path) -> None:
    if not (output / DISPATCHES).is_file():
        raise ValueError("Drain requires an initialized parallel output directory")
    with _admission_lock(output):
        (output / DRAIN_REQUEST).touch()


@contextmanager
def _interruptions():
    signals = [signal.SIGINT]
    if hasattr(signal, "SIGBREAK"):
        signals.append(signal.SIGBREAK)
    state = {"drain": False, "abort": False}

    def stop(signum, frame):
        state["abort"] = state["drain"] or signum == getattr(signal, "SIGBREAK", None)
        state["drain"] = True

    previous = {item: signal.signal(item, stop) for item in signals}
    try:
        yield state
    finally:
        for item, handler in previous.items():
            signal.signal(item, handler)


def _ledger(plan, existing, active, next_slot):
    ledger = _budget_state(plan, existing, next_slot=next_slot)
    reservations = plan["reservations_gross_usd"]
    ledger["active_reservations_gross_usd"] = {run_id: reservations[run_id] for run_id in active}
    partial = {}
    unresolved = {}
    for run_id in ledger["unresolved_runs"]:
        value = (existing[run_id].get("cost") or {}).get("gemini", {}).get("known_gross_usd_estimate")
        if is_amount(value):
            partial[run_id] = value
        unresolved[run_id] = max(0, reservations[run_id] - partial.get(run_id, 0))
    ledger["known_partial_gross_by_unresolved_run"] = partial
    ledger["unresolved_reservations_gross_usd"] = unresolved
    ledger["recorded_known_gross_usd"] = math.fsum((ledger["recorded_known_gross_usd"], *partial.values()))
    ledger["prior_batches_known_gross_usd"] = plan.get("prior_batches_known_gross_usd", 0)
    held = math.fsum((*ledger["active_reservations_gross_usd"].values(), *unresolved.values()))
    ledger["total_committed_gross_usd"] = math.fsum((ledger["recorded_known_gross_usd"], held,
                                                  ledger["prior_batches_known_gross_usd"]))
    ledger["remaining_uncommitted_gross_usd"] = plan["approved_gross_usd"] - ledger["total_committed_gross_usd"]
    if ledger["blocker"] is None and ledger["next_reservation_gross_usd"] > ledger["remaining_uncommitted_gross_usd"] + 1e-12:
        ledger["blocker"] = "The next slot would exceed the approved gross budget after prior charges and active reservations."
    return ledger


def schedule_parallel(output, slots, metadata, *, concurrency, admit, launch, recover, retained=None,
                      resume_drained=False, poll_interval=0.1, pressure=None):
    """Run a single cohort at a time with a write-ahead record of every admission."""
    waves = fixed_waves(slots)
    if concurrency not in CONCURRENCY:
        raise ValueError("Parallel concurrency must be 1, 2 or 4")
    retained = retained or {}
    spending = metadata["spending_plan"]
    ranked = {slot.run_id: slot for slot in slots}
    if (set(retained) - ranked.keys() or set(spending["reservations_gross_usd"]) != ranked.keys()
            or not is_amount(spending["approved_gross_usd"], positive=True)
            or not is_amount(spending.get("prior_batches_known_gross_usd", 0))
            or not all(is_amount(item) for item in spending["reservations_gross_usd"].values())):
        raise ValueError("Invalid frozen spending plan or retained slots")
    plan = {"metadata": metadata, "runs": [asdict(slot) for slot in slots],
            "parallel": {"concurrency": concurrency, "waves": [[slot.run_id for slot in wave] for wave in waves],
                         "retained_runs": {key: digest(value) for key, value in retained.items()}}}
    with exclusive_directory(output), _interruptions() as signals:
        path = output / "matrix.json"
        if path.exists():
            if digest(read_json(path)) != digest(plan):
                raise ValueError("Existing matrix has a different frozen execution identity")
        else:
            write_json(path, plan)
        dispatch_path = output / DISPATCHES
        dispatches = read_json(dispatch_path) if dispatch_path.exists() else {}
        if (set(dispatches) - ranked.keys() or set(dispatches) & retained.keys()
                or any(ranked[key].order != record["rank"]
                       or record["reserved_gross_usd"] != spending["reservations_gross_usd"][key]
                       for key, record in dispatches.items())):
            raise ValueError("Parallel dispatch journal differs from the frozen matrix")
        if not dispatch_path.exists():
            write_json(dispatch_path, dispatches)
        drain = output / DRAIN_REQUEST
        journal = RunEvidence(output)
        if resume_drained:
            with _admission_lock(output):
                if drain.exists():
                    drain.unlink()
                    journal.event("coordinator_drain_cleared", {})
        existing = dict(retained)
        active = {}
        configuration_hash = digest(metadata)
        drain_observed = False
        memory_pause = None
        last_observation = None
        observation_time = None
        reported_active = None
        telemetry_write_error = None

        def settle(slot, record, *, reason):
            recover(slot, record)
            evidence = RunEvidence(output / slot.run_id)
            if not evidence.manifest.exists():
                evidence.start({**asdict(slot), "configuration_sha256": configuration_hash,
                                "human_interventions": [], "parallel_dispatch": record})
                evidence.event("scheduler_interruption", {"reason": reason})
            current = read_json(evidence.manifest)
            if (current["status"] not in TERMINAL | {"running"}
                    or current.get("configuration_sha256") != configuration_hash
                    or current.get("parallel_dispatch") != record
                    or any(current.get(key) != value for key, value in asdict(slot).items())):
                raise ValueError(f"Invalid run manifest for {slot.run_id}")
            rates = metadata["effective_rates"][slot.model_id]
            accounted = _account(evidence, metadata, rates)
            if current["status"] == "running":
                return evidence.reconcile(account=lambda: accounted)
            recorded = (current.get("cost") or {}).get("gross_usd")
            gross = accounted["cost"]["gross_usd"]
            if (is_amount(recorded) and is_amount(gross)
                    and math.isclose(recorded, gross, rel_tol=0, abs_tol=1e-12)):
                return current
            if (recorded is None and gross is None and current.get("cost") == accounted["cost"]
                    and current.get("billing_reconciliation") == accounted["billing_reconciliation"]):
                return current
            return {**current, "cost": {**accounted["cost"], "gross_usd": None, "status": "unknown"},
                    "billing_reconciliation": {**accounted["billing_reconciliation"],
                                               "terminal_accounting_changed": True}}

        def drained():
            nonlocal drain_observed
            if signals["drain"]:
                drain.touch()
            requested = drain.exists()
            if requested and not drain_observed:
                journal.event("coordinator_drain_observed", {"active_runs": list(active)})
                drain_observed = True
            return requested

        def latch_pressure(pause):
            nonlocal memory_pause, telemetry_write_error
            if memory_pause is None:
                memory_pause = pause
                try:
                    journal.event("coordinator_memory_paused", {**pause, "active_runs": list(active)})
                except Exception as error:
                    telemetry_write_error = f"Unable to journal the memory pause ({type(error).__name__})."

        def check_pressure(*, force=False):
            nonlocal last_observation, observation_time, reported_active, telemetry_write_error
            if pressure is None:
                return None
            try:
                pause = pressure.check(force=force)
                observation = pressure.observation
            except Exception as error:
                pause = {"status": "paused", "reason": "Live memory monitoring is unavailable.", "sample": None,
                         "telemetry_status": "unavailable", "error_type": type(error).__name__, "error": str(error)}
                observation = last_observation if last_observation == pause else pause
            if pause is not None:
                latch_pressure(pause)
            if observation is None:
                return memory_pause
            active_runs = list(active)
            if observation is not last_observation or active_runs != reported_active:
                heartbeat = now()
                if observation is not last_observation:
                    observation_time = heartbeat
                last_observation = observation
                reported_active = active_runs
                report = {**observation, "active_runs": active_runs, "observed_at": observation_time,
                          "updated_at": heartbeat}
                if memory_pause is not None:
                    report.update(status="paused", reason=memory_pause["reason"])
                try:
                    write_json(output / MEMORY_PRESSURE, report)
                except Exception as error:
                    telemetry_write_error = f"Unable to publish live memory telemetry ({type(error).__name__})."
                    latch_pressure({"status": "paused", "reason": telemetry_write_error,
                                    "sample": observation.get("sample")})
            return memory_pause

        def publish(*, blocker=None):
            check_pressure()
            next_slot = next((item for item in ranked if item not in existing and item not in active), None)
            ledger = _ledger(spending, existing, active, next_slot)
            ledger["draining"] = drained()
            if memory_pause is not None:
                ledger["memory_pressure"] = memory_pause
                blocker = blocker or memory_pause["reason"]
            if telemetry_write_error is not None:
                ledger["memory_telemetry_write_error"] = telemetry_write_error
            ledger["blocker"] = ledger["blocker"] or blocker
            write_json(output / "spending.json", ledger)
            index_runs(output, [existing[key] for key in ranked if key in existing])
            return ledger

        def admit_cohort(cohort):
            try:
                resources = admit(cohort)
            except (OSError, RuntimeError, ValueError) as error:
                journal.event("cohort_resources_refused", {"runs": [slot.run_id for slot in cohort],
                                                           "reason": str(error)})
                publish(blocker=f"Resource admission refused: {error}")
                return None
            if [item.run_id for item in resources] != [slot.run_id for slot in cohort]:
                raise ValueError("Resource admission changed the ranked cohort")
            return resources

        for key, slot in ranked.items():
            directory = output / key
            if key in dispatches:
                existing[key] = settle(slot, dispatches[key], reason="Recovered a durable admission")
            elif directory.exists():
                raise ValueError(f"Unexpected slot directory without coordinator ownership: {directory}")
        publish()
        for wave_number, wave in enumerate(waves, 1):
            for start in range(0, len(wave), concurrency):
                cohort = [slot for slot in wave[start:start + concurrency] if slot.run_id not in existing]
                if not cohort:
                    continue
                ledger = publish()
                if ledger["blocker"] or ledger["draining"]:
                    return [existing[key] for key in ranked if key in existing]
                reserve = math.fsum(spending["reservations_gross_usd"][slot.run_id] for slot in cohort)
                if reserve > ledger["remaining_uncommitted_gross_usd"] + 1e-12:
                    journal.event("cohort_budget_refused", {"runs": [slot.run_id for slot in cohort],
                                                           "required_gross_usd": reserve,
                                                           "available_gross_usd": ledger["remaining_uncommitted_gross_usd"]})
                    publish(blocker="The frozen cohort does not fit the remaining approved gross budget.")
                    return [existing[key] for key in ranked if key in existing]
                if admit_cohort(cohort) is None:
                    return [existing[key] for key in ranked if key in existing]
                with _admission_lock(output):
                    if drained():
                        publish()
                        return [existing[key] for key in ranked if key in existing]
                    if check_pressure(force=True):
                        publish()
                        return [existing[key] for key in ranked if key in existing]
                    # Pressure telemetry checks emergency floors. Acquire fresh cohort
                    # capacity under the lock before recording any reservation.
                    resources = admit_cohort(cohort)
                    if resources is None:
                        return [existing[key] for key in ranked if key in existing]
                    if drained():
                        publish()
                        return [existing[key] for key in ranked if key in existing]
                    admitted_at = now()
                    records = {slot.run_id: {
                        "rank": slot.order, "wave": wave_number, "admitted_at": admitted_at,
                        "reserved_gross_usd": spending["reservations_gross_usd"][slot.run_id],
                        "resources": asdict(resource),
                    } for slot, resource in zip(cohort, resources, strict=True)}
                    dispatches.update(records)
                    write_json(dispatch_path, dispatches)
                active.update(dict.fromkeys(records))
                publish()
                children = {}
                launch_error = None
                try:
                    for slot in cohort:
                        if signals["abort"]:
                            break
                        try:
                            children[slot.run_id] = launch(slot, records[slot.run_id])
                        except (OSError, RuntimeError, ValueError) as error:
                            launch_error = f"Slot process launch failed ({type(error).__name__})."
                            drain.touch()
                            break
                    while children and not signals["abort"]:
                        already_paused = memory_pause is not None
                        if check_pressure() and not already_paused:
                            publish()
                        for key, child in list(children.items()):
                            code = child.poll()
                            if code is None:
                                continue
                            child.close()
                            del children[key]
                            existing[key] = settle(ranked[key], records[key], reason=f"Slot process exited with code {code}")
                            del active[key]
                            publish()
                        if children:
                            drained()
                            time.sleep(poll_interval)
                finally:
                    cleanup_errors = []
                    for child in children.values():
                        try:
                            child.stop()
                        except Exception as error:
                            cleanup_errors.append(error)
                        try:
                            child.close()
                        except Exception as error:
                            cleanup_errors.append(error)
                    for key in list(active):
                        try:
                            existing[key] = settle(ranked[key], records[key], reason=launch_error or "Coordinator interrupted")
                        except Exception as error:
                            cleanup_errors.append(error)
                            continue
                        del active[key]
                    if cleanup_errors:
                        publish(blocker="Slot cleanup or reconciliation failed. Recovery is required before dispatch.")
                        raise RuntimeError("Slot cleanup or reconciliation failed. Recovery is required before dispatch.") from cleanup_errors[0]
                    publish(blocker=launch_error)
    return [existing[key] for key in ranked if key in existing]
