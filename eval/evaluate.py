#!/usr/bin/env python3
"""Method-agnostic evaluation for saved pose-uncertainty predictions."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))

import synthetic_pose

OPTIMAL_STATUSES = {"optimal", "optimal_inaccurate"}
LARGE_VOLUME = 1.0e30


def stack_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Stack a pose using the paper's column-major vec(R) convention."""
    return np.concatenate([R.flatten(order="F"), t])


def stack_pose_quat(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Stack a pose in quaternion form: [q; t] with q=[w,x,y,z]."""
    from synthetic_pose import matrix_to_quaternion
    q = matrix_to_quaternion(R)
    return np.concatenate([q, t])


def ellipsoid_coverage(H: np.ndarray, problem: dict, tol: float = 1e-5) -> tuple[bool, float]:
    center = stack_pose(problem["R_center"], problem["t_center"])
    truth = stack_pose(problem["R_gt"], problem["t_gt"])
    delta = truth - center
    value = float(delta @ H @ delta)
    return value <= 1.0 + tol, value


def sphere_coverage(lam: float, problem: dict, tol: float = 1e-5) -> tuple[bool, float]:
    center = stack_pose(problem["R_center"], problem["t_center"])
    truth = stack_pose(problem["R_gt"], problem["t_gt"])
    delta = truth - center
    value = float(lam * (delta @ delta))
    return value <= 1.0 + tol, value


def translation_ellipsoid_volume(H: np.ndarray) -> float:
    P_t = np.zeros((3, 12))
    P_t[:, 9:12] = np.eye(3)
    H_inv = np.linalg.pinv(H)
    H_t_inv = P_t @ H_inv @ P_t.T
    H_t = np.linalg.pinv(H_t_inv)
    det = float(np.linalg.det(H_t))
    if not np.isfinite(det) or det <= 0:
        return LARGE_VOLUME
    return float((4.0 * math.pi / 3.0) / math.sqrt(det))


def translation_block_volume(H_t: np.ndarray) -> float:
    det = float(np.linalg.det(0.5 * (H_t + H_t.T)))
    if not np.isfinite(det) or det <= 0:
        return LARGE_VOLUME
    return float((4.0 * math.pi / 3.0) / math.sqrt(det))


def rotation_block_volume(H_r: np.ndarray, R_center: np.ndarray) -> float:
    """Rotation block volume following the paper's Eq. 17-18 mapping."""
    transform = np.kron(R_center.T, np.eye(3))
    H_centered = transform.T @ H_r @ transform
    H_centered_inv = np.linalg.pinv(H_centered)

    P_theta = np.zeros((3, 9))
    P_theta[0, 2 + 3 * 1] = 1.0
    P_theta[0, 1 + 3 * 2] = -1.0
    P_theta[1, 0 + 3 * 2] = 1.0
    P_theta[1, 2 + 3 * 0] = -1.0
    P_theta[2, 1 + 3 * 0] = 1.0
    P_theta[2, 0 + 3 * 1] = -1.0

    H_theta = 4.0 * np.linalg.pinv(P_theta @ H_centered_inv @ P_theta.T)
    eigvals = np.linalg.eigvalsh(np.linalg.pinv(H_theta))
    eigvals = np.maximum(eigvals, 0.0)
    sin_axes = np.minimum(np.sqrt(eigvals), 1.0)
    axes_deg = np.arcsin(sin_axes) * 180.0 / math.pi
    if not np.all(np.isfinite(axes_deg)):
        return LARGE_VOLUME
    return float((4.0 * math.pi / 3.0) * np.prod(axes_deg))


def rotation_ellipsoid_volume(H: np.ndarray, R_center: np.ndarray) -> float:
    """Rotation marginal volume following the paper's Eq. 17-18 mapping."""
    P_r = np.zeros((9, 12))
    P_r[:, :9] = np.eye(9)
    H_inv = np.linalg.pinv(H)
    H_r = np.linalg.pinv(P_r @ H_inv @ P_r.T)
    return rotation_block_volume(H_r, R_center)


def sphere_translation_volume(lam: float) -> float:
    if lam <= 0 or not np.isfinite(lam):
        return LARGE_VOLUME
    return float((4.0 * math.pi / 3.0) / (lam ** 1.5))


def sphere_rotation_volume(lam: float, R_center: np.ndarray) -> float:
    if lam <= 0 or not np.isfinite(lam):
        return LARGE_VOLUME
    return rotation_ellipsoid_volume(lam * np.eye(12), R_center)


def stabilized_logdet_psd(H: np.ndarray) -> float:
    """Log det for a numerically PSD shape matrix, used only as a diagnostic."""
    H = 0.5 * (H + H.T)
    eigvals = np.linalg.eigvalsh(H)
    if np.min(eigvals) < -1e-7:
        return float("nan")
    eigvals = np.maximum(eigvals, 1e-15)
    return float(np.sum(np.log(eigvals)))


def finite_mean(values: list[float], default: float = 0.0) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float(default)
    return float(arr.mean())


def evaluate_method(name: str, method: dict, problems: list[dict]) -> tuple[dict, dict]:
    statuses = [str(s) for s in method.get("statuses", [])]
    solve_times = [float(s) for s in method.get("solve_times", [])]
    representation = method.get("representation")

    coverage_flags: list[bool] = []
    trans_vols: list[float] = []
    rot_vols: list[float] = []
    joint_log_dets: list[float] = []
    successes = 0

    if representation == "ellipsoid" or representation == "ellipsoid_quat":
        use_quat = representation == "ellipsoid_quat"
        matrices = method.get("H", [])
        for idx, problem in enumerate(problems):
            status = statuses[idx] if idx < len(statuses) else "missing"
            H_raw = matrices[idx] if idx < len(matrices) else None
            if status not in OPTIMAL_STATUSES or H_raw is None:
                coverage_flags.append(False)
                trans_vols.append(LARGE_VOLUME)
                rot_vols.append(LARGE_VOLUME)
                continue
            H = np.asarray(H_raw, dtype=float)
            H = 0.5 * (H + H.T)
            successes += 1
            if use_quat:
                center = stack_pose_quat(problem["R_center"], problem["t_center"])
                truth = stack_pose_quat(problem["R_gt"], problem["t_gt"])
                delta = truth - center
                value = float(delta @ H @ delta)
                coverage_flags.append(bool(value <= 1.0 + 1e-5))
                # Quaternion form: H is 7×7, marginalize manually
                H_inv = np.linalg.pinv(H)
                H_t_inv = H_inv[4:7, 4:7]
                H_t = np.linalg.pinv(H_t_inv)
                trans_vols.append(translation_block_volume(H_t))
                # Rotation: quaternion marginalization per paper Appendix D-C
                H_q_inv = H_inv[0:4, 0:4]
                H_q = np.linalg.pinv(H_q_inv)
                from synthetic_pose import matrix_to_quaternion
                q_bar = matrix_to_quaternion(problem["R_center"])
                # P_theta projects from 4D quaternion to 3D axis-angle
                P_theta = np.zeros((3, 4))
                P_theta[:, 1:4] = np.eye(3)
                Omega2_qbar = np.array([
                    [q_bar[0], -q_bar[1], -q_bar[2], -q_bar[3]],
                    [q_bar[1],  q_bar[0],  q_bar[3], -q_bar[2]],
                    [q_bar[2], -q_bar[3],  q_bar[0],  q_bar[1]],
                    [q_bar[3],  q_bar[2], -q_bar[1],  q_bar[0]],
                ])
                inner = Omega2_qbar.T @ H_q @ Omega2_qbar
                H_theta = np.linalg.pinv(P_theta @ np.linalg.pinv(inner) @ P_theta.T)
                eigvals = np.linalg.eigvalsh(np.linalg.pinv(H_theta))
                eigvals = np.maximum(eigvals, 0.0)
                sin_axes = np.minimum(np.sqrt(eigvals), 1.0)
                axes_deg = np.arcsin(sin_axes) * 180.0 / math.pi
                if np.all(np.isfinite(axes_deg)):
                    rot_vols.append(float((4.0 * math.pi / 3.0) * np.prod(axes_deg)))
                else:
                    rot_vols.append(LARGE_VOLUME)
                joint_log_dets.append(stabilized_logdet_psd(H))
            else:
                inside, value = ellipsoid_coverage(H, problem)
                coverage_flags.append(bool(inside))
                trans_vols.append(translation_ellipsoid_volume(H))
                rot_vols.append(rotation_ellipsoid_volume(H, problem["R_center"]))
                joint_log_dets.append(stabilized_logdet_psd(H))
    elif representation == "sphere":
        lambdas = method.get("lambda", [])
        for idx, problem in enumerate(problems):
            status = statuses[idx] if idx < len(statuses) else "missing"
            lam = lambdas[idx] if idx < len(lambdas) else None
            if status not in OPTIMAL_STATUSES or lam is None or float(lam) <= 0:
                coverage_flags.append(False)
                trans_vols.append(LARGE_VOLUME)
                rot_vols.append(LARGE_VOLUME)
                continue
            lam = float(lam)
            successes += 1
            inside, value = sphere_coverage(lam, problem)
            coverage_flags.append(bool(inside))
            trans_vols.append(sphere_translation_volume(lam))
            rot_vols.append(sphere_rotation_volume(lam, problem["R_center"]))
            joint_log_dets.append(12.0 * math.log(lam))
    elif representation == "separated_ellipsoid":
        rot_statuses = [str(s) for s in method.get("rotation_statuses", [])]
        trans_statuses = [str(s) for s in method.get("translation_statuses", [])]
        h_rots = method.get("H_rotation", [])
        h_trans = method.get("H_translation", [])
        for idx, problem in enumerate(problems):
            status_r = rot_statuses[idx] if idx < len(rot_statuses) else "missing"
            status_t = trans_statuses[idx] if idx < len(trans_statuses) else "missing"
            H_r_raw = h_rots[idx] if idx < len(h_rots) else None
            H_t_raw = h_trans[idx] if idx < len(h_trans) else None
            if (
                status_r not in OPTIMAL_STATUSES
                or status_t not in OPTIMAL_STATUSES
                or H_r_raw is None
                or H_t_raw is None
            ):
                coverage_flags.append(False)
                trans_vols.append(LARGE_VOLUME)
                rot_vols.append(LARGE_VOLUME)
                continue

            H_r = 0.5 * (np.asarray(H_r_raw, dtype=float) + np.asarray(H_r_raw, dtype=float).T)
            H_t = 0.5 * (np.asarray(H_t_raw, dtype=float) + np.asarray(H_t_raw, dtype=float).T)
            center = stack_pose(problem["R_center"], problem["t_center"])
            truth = stack_pose(problem["R_gt"], problem["t_gt"])
            delta = truth - center
            rot_value = float(delta[:9] @ H_r @ delta[:9])
            trans_value = float(delta[9:] @ H_t @ delta[9:])
            successes += 1
            coverage_flags.append(rot_value <= 1.0 + 1e-5 and trans_value <= 1.0 + 1e-5)
            trans_vols.append(translation_block_volume(H_t))
            rot_vols.append(rotation_block_volume(H_r, problem["R_center"]))
            joint_log_dets.append(stabilized_logdet_psd(H_r) + stabilized_logdet_psd(H_t))
    else:
        raise ValueError(f"{name}: unsupported representation {representation!r}")

    n = max(len(problems), 1)
    joint_log_det = finite_mean(joint_log_dets, default=-LARGE_VOLUME)
    joint_log_volume_nats = finite_mean([-0.5 * v for v in joint_log_dets], default=LARGE_VOLUME)
    metrics = {
        "coverage": float(sum(coverage_flags) / n),
        "translation_volume": finite_mean(trans_vols, default=LARGE_VOLUME),
        "rotation_volume": finite_mean(rot_vols, default=LARGE_VOLUME),
        "solve_time_ms": finite_mean([1000.0 * t for t in solve_times], default=0.0),
        "success_rate": float(successes / n),
        "joint_log_volume_nats": joint_log_volume_nats,
    }
    diagnostics = {
        "joint_log_det": joint_log_det,
        "joint_log_volume_nats": joint_log_volume_nats,
    }
    return metrics, diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="checkpoints/synthetic_predictions.json")
    parser.add_argument("--output", default="scoring/scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = ROOT / args.predictions
    out_path = ROOT / args.output
    with pred_path.open() as f:
        predictions = json.load(f)

    meta = predictions["metadata"]
    problems, _ = synthetic_pose.create_conformal_dataset(
        n_problems=int(meta["n_problems"]),
        num_keypoints=int(meta["num_keypoints"]),
        noise_std=float(meta["noise_std"]),
        center_noise_std=float(meta["center_noise_std"]),
        object_scale=float(meta.get("object_scale", 0.12)),
        alpha=float(meta["alpha"]),
        n_calibration=int(meta["n_calibration"]),
        calibration_seed=int(meta["calibration_seed"]),
        eval_seed=int(meta["eval_seed"]),
    )

    results = {}
    diagnostics = {}
    for name, method in predictions.get("methods", {}).items():
        results[name], diagnostics[name] = evaluate_method(name, method, problems)
        print(f"{name}: {results[name]}")
        print(f"{name} diagnostics: {diagnostics[name]}")

    scores = {
        "experiments": {
            "synthetic_pose_uncertainty": {
                "results": results,
                "_diagnostics": diagnostics,
            }
        }
    }

    # Add relaxation_hierarchy experiment if both order1 and order2 exist
    order1 = results.get("slue_rm_order1")
    order2 = results.get("slue_quat_order2")
    if order1 and order2:
        scores["experiments"]["relaxation_hierarchy"] = {
            "results": {
                "slue_rm_order1": {
                    "translation_volume": order1["translation_volume"],
                    "rotation_volume": order1["rotation_volume"],
                    "joint_log_volume_nats": diagnostics["slue_rm_order1"]["joint_log_volume_nats"],
                    "solve_time_ms": order1["solve_time_ms"],
                },
                "slue_quat_order2": {
                    "translation_volume": order2["translation_volume"],
                    "rotation_volume": order2["rotation_volume"],
                    "joint_log_volume_nats": diagnostics["slue_quat_order2"]["joint_log_volume_nats"],
                    "solve_time_ms": order2["solve_time_ms"],
                },
            }
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
