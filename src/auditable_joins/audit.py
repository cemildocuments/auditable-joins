"""Anytime audit and repair, with outcome-adaptive allocation."""
import time
import hashlib
import numpy as np
from .core import LazyPermutation, evaluate
from .inference import upper_count


def audit(frame, initial, target=0.95, delta=0.05, seed=0,
          method="adaptive", h=4, repair=True, max_samples=None,
          batch=1024, truth_size=None, log_every=1, atom_weight=0.5,
          return_pairs=False):
    if method == "unstratified":
        h = 1
    frames = frame.strata(h)
    H = len(frames)
    if H == 0:
        empty={"certified": True, "lower": 1.0, "samples": 0,
               "verified": 0, "repaired": 0, "found":0,"upper":0,
               "owner_checks":0,"true_recall":1.,"seconds":0.,"history":[],
               "frame_by_stratum":[],"sampled_by_stratum":[],"positive_by_stratum":[],
               "recovered_pair_sha256":hashlib.sha256(b'').hexdigest()}
        if return_pairs:empty['output_pairs']=np.sort(np.asarray(initial,dtype=np.int64))
        return empty
    sizes = np.array([f.size for f in frames], dtype=np.int64)
    sampled = np.zeros(H, np.int64)
    successes = np.zeros(H, np.int64)
    upper = sizes.copy()
    streams = [LazyPermutation(f.size, np.random.default_rng(s))
               for f,s in zip(frames, np.random.SeedSequence(seed).spawn(H))]
    initial = np.sort(np.asarray(initial, np.int64))
    F = len(initial)
    verified, owner_checks = 0, 0
    repaired_ids = []
    history = []
    max_samples = frame.size if max_samples is None else min(frame.size, int(max_samples))
    t0 = time.perf_counter()
    step = 0
    lower = F/(F+int(upper.sum())) if F+upper.sum() else 1.
    while lower < target and sampled.sum() < max_samples:
        active = np.flatnonzero(sampled < sizes)
        if len(active) == 0:
            break
        untouched = [j for j in active if sampled[j] == 0]
        if untouched:
            j = int(untouched[0])
        elif method == "proportional":
            j = int(active[np.argmin(sampled[active]/sizes[active])])
        elif method == "neyman":
            ph = (successes[active]+0.5)/(sampled[active]+1)
            weights = sizes[active]*np.sqrt(ph*(1-ph))
            j = int(active[np.argmax(weights/(sampled[active]+batch))])
        elif method == "adaptive":
            # One-batch plug-in forecast of progress in the certification
            # deficit U - S/r. This is a scheduling heuristic, not a theorem.
            scores = []
            for k in active:
                b = min(batch, int(sizes[k]-sampled[k]))
                ph = (successes[k]+0.5)/(sampled[k]+1)
                pred_s = min(int(sizes[k]), int(successes[k]+round(b*ph)))
                pred_u = min(int(upper[k]), upper_count(sizes[k],sampled[k]+b,pred_s,delta/H,atom_weight))
                progress = upper[k]-pred_u+(b*ph/target if repair else 0)
                scores.append(progress/b)
            j = int(active[np.argmax(scores)])
        else:
            j = int(active[0])
        b = min(batch, int(sizes[j]-sampled[j]), int(max_samples-sampled.sum()))
        slots = streams[j].take(b)
        y, ids, n_ver, n_owner = evaluate(frames[j],slots,initial)
        sampled[j] += b
        successes[j] += int(y.sum())
        verified += int(n_ver)
        owner_checks += int(n_owner)
        repaired_ids.extend(ids[ids >= 0].tolist())
        upper[j] = max(successes[j], min(upper[j], upper_count(sizes[j],sampled[j],successes[j],delta/H,atom_weight)))
        # Retaining a running minimum is justified by time-uniform coverage.
        total_s = int(successes.sum()) if repair else 0
        denom = F+int(upper.sum())
        lower = min(1., (F+total_s)/denom) if denom else 1.
        step += 1
        if step % log_every == 0 or lower >= target:
            history.append({"samples":int(sampled.sum()), "verified":verified,
                            "found":int(successes.sum()), "upper":int(upper.sum()),
                            "lower":float(lower), "seconds":time.perf_counter()-t0,
                            "true_recall":(F+total_s)/truth_size if truth_size else 1.})
    actual_repaired = int(successes.sum()) if repair else 0
    result = {"certified":bool(lower>=target), "lower":float(lower),
            "samples":int(sampled.sum()), "verified":verified,
            "owner_checks":owner_checks, "repaired":actual_repaired,
            "found":int(successes.sum()), "upper":int(upper.sum()),
            "seconds":time.perf_counter()-t0,
            "true_recall":(F+actual_repaired)/truth_size if truth_size else 1.,
            "sampled_by_stratum":sampled.tolist(), "positive_by_stratum":successes.tolist(),
            "frame_by_stratum":sizes.tolist(), "history":history}
    recovered=np.sort(np.asarray(repaired_ids if repair else [],dtype=np.int64))
    result['recovered_pair_sha256']=hashlib.sha256(recovered.tobytes()).hexdigest()
    if return_pairs:
        result['output_pairs']=np.sort(np.concatenate([initial,recovered]))
    return result
