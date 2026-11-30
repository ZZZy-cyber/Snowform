"""Audit physical caches and the matched wake-only counterfactual. Run with NumPy."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene import LENGTH, STATIONS, half_width, pose, rocker, thickness


def records(cache):
    with (cache / "diagnostics.csv").open() as stream:
        rows = csv.reader(stream)
        headers = next(rows)
        columns = zip(*rows)
        return {name: np.array(values, dtype=float) for name, values in zip(headers, columns)}


def frames(cache):
    return sorted((cache / "frames").glob("frame_[0-9][0-9][0-9][0-9].npz"))


def quantile(values, masses, fraction):
    if not len(values):
        return 0.
    order = np.argsort(values)
    cumulative = np.cumsum(masses[order], dtype=float)
    return float(values[order[np.searchsorted(cumulative, fraction * cumulative[-1])]])


def board_penetration(pos, center, rotation, support_radius):
    """Center vs analytic solid. Inside distances use a 0.5 mm polyline per curved face."""
    q = (pos-center) @ rotation
    u, lateral, z = q.T
    extent = LENGTH/2
    near = ((np.abs(u) < extent+support_radius) &
            (np.abs(lateral) < .072+support_radius) &
            (z >= -support_radius) & (z <= .14+support_radius))
    u, lateral, z = u[near], np.abs(lateral[near]), z[near]
    u_clipped = np.clip(u, -extent, extent)
    width = half_width(u_clipped)
    base = rocker(u_clipped)
    top = base + thickness(u_clipped)
    inside = (u == u_clipped) & (lateral < width) & (z > base) & (z < top)
    # This coordinate-wise distance replicates the solver's particle contact envelope
    # on the exterior; near slope changes it is an upper bound on true distance.
    dist_proxy = np.sqrt((u-u_clipped)**2 + np.maximum(0., lateral-width)**2 +
                         (z-np.clip(z, base, top))**2)
    overlaps = int(np.sum(dist_proxy < support_radius))
    ui, yi, zi = u[inside], lateral[inside], z[inside]
    if not len(ui):
        return np.array([]), overlaps, np.flatnonzero(near)[inside]
    # Inside any intersection of solids the distance to its boundary equals the
    # minimum distance to the complement of each individual solid. Upper/lower
    # constraints are extruded in y, the two sidecut faces are extruded in z.
    # End caps are exact. The vertical bounds imply penetration < 7.3 mm.
    # Searching +/- 10 mm suffices. Include all piece boundaries in that interval.
    offsets = .0005 * np.arange(-20, 21)
    samples = np.clip(ui[:, None] + offsets, -extent, extent)
    breaks = np.r_[STATIONS, -.8, -.65, .535, .8]
    extra = np.clip(breaks[None, :], samples[:, :1], samples[:, -1:])
    samples = np.sort(np.column_stack((samples, extra)), axis=1)
    du = np.diff(samples)
    def face_distance(qv, curve):
        dv = np.diff(curve)
        ru, rv = ui[:, None]-samples[:, :-1], qv[:, None]-curve[:, :-1]
        along = np.clip((du*ru + dv*rv)/np.maximum(du*du+dv*dv, 1.e-20), 0, 1)
        return np.sqrt(((ru-du*along)**2+(rv-dv*along)**2).min(axis=1))
    lower = rocker(samples)
    distances = np.minimum.reduce((extent-np.abs(ui), face_distance(yi, half_width(samples)),
                                   face_distance(zi, lower), face_distance(zi, lower+thickness(samples))))
    return distances, overlaps, np.flatnonzero(near)[inside]


def analyze(event, control, output):
    if not all((c / "complete.json").is_file() for c in (event, control)):
        raise ValueError("Both caches must contain complete.json.")
    run, baseline = records(event), records(control)
    conf, other = [json.loads((c / "config.json").read_text()) for c in (event, control)]
    paths, control_paths = frames(event), frames(control)
    if len(paths) != len(run["frame"]) or len(paths) != conf["samples"]:
        raise ValueError("The event must save every sample; pilot caches are not accepted.")
    if not other["wake_without_contact"] or not conf["ski_contact"]:
        raise ValueError("Expected a physically active ski and a matched wake-only control.")
    t = run["time_s"]
    if not np.array_equal(t, baseline["time_s"]) or len(t) < 3 or np.any(np.diff(t) <= 0):
        raise ValueError("Incompatible event/control time samples.")
    with np.load(event / "terrain_grid.npz") as g:
        x, y, h, dz, layers, virgin = [g[k] for k in ("x", "y", "h", "dz", "layers", "initial")]
        h, dz, layers = float(h), float(dz), int(layers)
    with np.load(control / "terrain_grid.npz") as g:
        if not np.array_equal(virgin, g["initial"]) or not np.array_equal(x, g["x"]) or not np.array_equal(y, g["y"]):
            raise ValueError("Initial reference beds differ.")
    with np.load(event / "wake_schedule.npz") as a, np.load(control / "wake_schedule.npz") as b:
        wake_match = all(np.array_equal(a[k], b[k]) for k in ("id", "step", "dt"))
    with np.load(control_paths[-1]) as f:
        control_ids, control_mass, control_surface = f["id"], f["mass"], f["surface"].astype(float)
    max_id = layers * virgin.size
    seen_high = np.zeros(max_id, dtype=bool)
    seen_rising = np.zeros_like(seen_high)
    seen_descending = np.zeros_like(seen_high)
    last_poses = [pose(time) for time in t]
    centers = np.stack([p[0] for p in last_poses])
    forward = np.stack([p[1][:2, 0] for p in last_poses])
    forward /= np.linalg.norm(forward, axis=1)[:, None]
    sideways = np.stack([-forward[:, 1], forward[:, 0]], axis=1)
    vxy = np.gradient(centers[:, :2], t, axis=0)
    vperp = np.sum(vxy * sideways, axis=1)
    vparallel = np.sum(vxy * forward, axis=1)
    underside_u = np.unique(np.r_[np.linspace(-LENGTH/2, LENGTH/2, 141), STATIONS])
    underside_u = np.repeat(underside_u, 9)
    underside_v = np.tile(np.linspace(-1., 1., 9), len(underside_u)//9) * half_width(underside_u)
    underside_local = np.column_stack((underside_u, underside_v, rocker(underside_u)))
    lowest_bed_gap = float("inf")
    bed_intrusions = tested_underboard = 0
    highest_surface_at_rest = lowest_surface_at_rest = None
    history = []
    penetrations = []
    peak_inside_mass = 0.
    overlapping_samples = embedded_samples = settled_inside_samples = 0
    max_penetration, max_penetration_frame = 0., 0
    previous = np.array([], dtype=int)
    max_mass_error = max_source_cell_relative_error = max_speed = 0.
    max_clearance = 0.
    max_bed_drift = 0.
    first_surface_at_rest = None
    reference_surface = None
    last_source_ids = None
    work = np.diff(run["contact_work_J"], prepend=0.)
    peak_frame = 0
    peak_high_mass = 0.
    last_direct = 0
    for i, path in enumerate(paths):
        with np.load(path) as f:
            ids = f["id"]
            if np.any((ids < 0) | (ids >= max_id)) or not np.array_equal(ids[:len(previous)], previous):
                raise ValueError(f"Source identity/order changed in {path.name}")
            if not np.isclose(float(f["t"]), t[i], atol=1e-8):
                raise ValueError(f"Inconsistent timestamp in {path.name}")
            pos, vel, state = f["pos"], f["velocity"], f["state"]
            mass, density, surface = f["mass"].astype(float), f["density"], f["surface"]
            contact = f["hit"].astype(bool)
            if not np.all(np.isin(state, [1, 2, 3])) or not all(np.isfinite(a).all() for a in (pos, vel, mass, surface)):
                raise ValueError(f"Unrecognized state or nonfinite arrays in {path.name}")
            if np.any(mass <= 0) or np.any(density <= 0):
                raise ValueError(f"Nonpositive mass or density in {path.name}")
            if not i and (len(ids) or not np.array_equal(surface, virgin)):
                raise ValueError("Initial frame is already disturbed.")
            # Source mass is initialized from density and the fixed volume of a virgin cell/layer.
            relative = np.abs(mass / (density.astype(float) * h*h*dz) - 1)
            max_source_cell_relative_error = max(max_source_cell_relative_error, float(relative.max(initial=0)))
            if np.any((pos[:, 0] < x[0]-h/2) | (pos[:, 0] > x[-1]+h/2) |
                      (pos[:, 1] < y[0]-h/2) | (pos[:, 1] > y[-1]+h/2)):
                raise ValueError(f"Parcel outside the saved bed in {path.name}")
            ix = np.clip(np.rint((pos[:, 0]-x[0])/h).astype(int), 0, len(x)-1)
            iy = np.clip(np.rint((pos[:, 1]-y[0])/h).astype(int), 0, len(y)-1)
            clearance = pos[:, 2] - virgin[iy, ix]
            high = (clearance > .12) & (state != 3)
            airborne = state == 2
            new = high & ~seen_high[ids]
            seen_high[ids[high]] = True
            seen_descending[ids[high & seen_rising[ids] & (vel[:, 2] < -.1)]] = True
            seen_rising[ids[high & (vel[:, 2] > .1)]] = True
            center, rotation = last_poses[i]
            under = center + underside_local @ rotation.T
            grid_xy = (under[:, :2] - [x[0], y[0]])/h
            cell = np.floor(grid_xy).astype(int)
            a, b = cell.T
            if np.any((a < 0)|(a+1 >= len(x))|(b < 0)|(b+1 >= len(y))):
                raise ValueError("Underside sample outside the cached bed.")
            fx, fy = (grid_xy-cell).T
            bed_z = ((1-fy)*((1-fx)*surface[b,a]+fx*surface[b,a+1]) +
                      fy*((1-fx)*surface[b+1,a]+fx*surface[b+1,a+1]))
            under_gap = under[:, 2]-bed_z
            tested_underboard += len(under_gap)
            bed_intrusions += np.count_nonzero(under_gap < 0)
            lowest_bed_gap = min(lowest_bed_gap, float(under_gap.min()))
            intrusion, overlaps, embedded = board_penetration(pos, center, rotation, .39*dz)
            if len(intrusion):
                penetrations.append(intrusion)
                peak_inside_mass = max(peak_inside_mass, float(mass[embedded].sum()))
                settled_inside_samples += int((state[embedded] == 3).sum())
                if intrusion.max() > max_penetration:
                    max_penetration = float(intrusion.max())
                    max_penetration_frame = i
            overlapping_samples += overlaps
            embedded_samples += len(embedded)
            high_mass = float(mass[high].sum())
            if high_mass > peak_high_mass:
                peak_frame, peak_high_mass = i, high_mass
            max_clearance = max(max_clearance, float(clearance[state != 3].max(initial=0)))
            new_direct = int(contact.sum()) - last_direct
            last_direct = int(contact.sum())
            total, landed, stored = mass.sum(), mass[state == 3].sum(), f["deposit_mass"].sum(dtype=float)
            max_mass_error = max(max_mass_error, abs(total-run["activated_mass_kg"][i]),
                                 abs(stored-landed), abs(landed-run["deposited_mass_kg"][i]))
            max_speed = max(max_speed, float(np.linalg.norm(vel, axis=1).max(initial=0)))
            history.append(dict(time_s=t[i], contact_work_increment_J=work[i], new_direct_sources=new_direct,
                                v_lateral_m_s=vperp[i], high_mass_kg=high_mass, new_high_mass_kg=mass[new].sum(),
                                directly_hit_high_mass_kg=mass[high & contact].sum(),
                                active_p95_height_above_virgin_m=quantile(clearance[high],mass[high],.95),
                                airborne_state_mass_kg=mass[airborne].sum(),
                                ski_support_overlap_points=overlaps, ski_center_inside_points=len(intrusion),
                                deepest_ski_center_inside_m=float(intrusion.max(initial=0))))
            if i and np.isclose(landed, total, atol=2e-6, rtol=0) and len(ids) and work[i] == 0:
                if reference_surface is None or not np.array_equal(ids, last_source_ids):
                    first_surface_at_rest = float(t[i])
                    reference_surface = surface.copy()
                    highest_surface_at_rest = surface.copy()
                    lowest_surface_at_rest = surface.copy()
                    max_bed_drift = 0.
                else:
                    highest_surface_at_rest = np.maximum(highest_surface_at_rest, surface)
                    lowest_surface_at_rest = np.minimum(lowest_surface_at_rest, surface)
                    max_bed_drift = max(max_bed_drift, float(np.abs(surface - reference_surface).max()))
                last_source_ids = ids
            else:
                reference_surface = None
            previous = ids
    with np.load(paths[peak_frame]) as f:
        pos = f["pos"]
        ix = np.rint((pos[:,0]-x[0])/h).astype(int)
        iy = np.rint((pos[:,1]-y[0])/h).astype(int)
        high = (f["state"] != 3) & (pos[:,2] > virgin[iy,ix] + .12)
        points = pos[high].astype(float)
        mass = f["mass"][high].astype(float)
        if not len(points):
            raise ValueError("No active parcel reached the specified clearance.")
        relative = points - np.average(points, weights=mass, axis=0)
        axes = np.linalg.eigh((relative.T * mass) @ relative / mass.sum())[1]
        principal = relative @ axes
        cloud_widths = [quantile(principal[:,j],mass,.95)-quantile(principal[:,j],mass,.05) for j in (2,1,0)]
        diameter = 2*f["radius"][high]
        diameters = [quantile(diameter, mass, q) for q in (.05,.5,.95)]
    with np.load(paths[-1]) as f:
        final = f["surface"].astype(float)
        ids, masses, state = f["id"], f["mass"].astype(float), f["state"]
        direct = f["hit"].astype(bool)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Source IDs repeat.")
        matched = np.array_equal(ids, control_ids) and np.array_equal(f["mass"], control_mass)
        cohort = seen_high[ids]
        looped = cohort & seen_descending[ids] & (state == 3)
        mass_high = float(masses[cohort].sum())
        mass_landed = float(masses[cohort & (state == 3)].sum())
        layer_index = ids % layers
        src_y, src_x = np.divmod(ids // layers, len(x))
        footprint = np.zeros_like(virgin, dtype=bool)
        footprint[src_y, src_x] = True
    if not np.any(footprint):
        raise ValueError("Empty event footprint.")
    # At each 20 cm along-travel strip within the central 90% of contact work,
    # compare the same cell to both the starting terrain and the wake-only endpoint.
    positive_work = np.maximum(work, 0)
    cumulative = np.cumsum(positive_work)
    if cumulative[-1] <= 0:
        raise ValueError("No positive external ski work.")
    i0, i1 = np.searchsorted(cumulative, np.array([.05, .95])*cumulative[-1])
    start_x, end_x = centers[i0, 0], centers[i1, 0]
    strip_edges = np.arange(start_x, end_x+.20, .20)
    depth = virgin - final
    added_depth = control_surface - final
    strip_depth = []
    for lo, hi in zip(strip_edges, strip_edges[1:]):
        mask = footprint & ((x >= lo) & (x < min(hi, end_x)))
        if np.any(mask):
            strip_depth.append(dict(x_m=float(lo), depth_p90_m=float(np.quantile(depth[mask],.9)),
                                    extra_depth_vs_control_p90_m=float(np.quantile(added_depth[mask],.9))))
    bins = np.linspace(t[i0], t[i1], 11)
    fresh = np.array([r["new_high_mass_kg"] for r in history])
    window_mass, _ = np.histogram(t, bins=bins, weights=fresh)
    peak_control = float(baseline["mass_above_virgin_plus_12cm_kg"].max())
    if reference_surface is not None:
        lasting_cut = np.count_nonzero(virgin-highest_surface_at_rest > .01)*h*h
        lasting_bank = np.count_nonzero(lowest_surface_at_rest-virgin > .01)*h*h
    else:
        lasting_cut = lasting_bank = 0.
    if not matched or not wake_match:
        raise ValueError("Control uses different source IDs or initial mass.")
    checks = dict(source_mass_matches_cell_density=max_source_cell_relative_error < 1.e-5,
                  resolved_mass_budget_closes=max_mass_error < 2.e-5,
                  matched_wake_only_control=matched and wake_match and baseline["contact_rows"][-1] == 0,
                  ski_does_positive_work=run["contact_work_J"][-1] > 0,
                  lateral_motion_in_work_window=np.max(np.abs(vperp[i0:i1+1])) > 0,
                  spray_exceeds_wake_only_control=peak_high_mass > peak_control,
                  observed_rise_descent_and_deposition=np.any(looped),
                  no_sampled_material_center_inside_ski=embedded_samples == 0,
                  no_sampled_ski_underside_below_current_bed=bed_intrusions == 0,
                  persistent_cut_with_positive_bank=lasting_cut > 0 and lasting_bank > 0 and
                                                     first_surface_at_rest < t[-1] and all(
                        row["extra_depth_vs_control_p90_m"] > .01 for row in strip_depth))
    report = dict(
        event=str(event.relative_to(ROOT) if event.is_relative_to(ROOT) else event),
        control=str(control.relative_to(ROOT) if control.is_relative_to(ROOT) else control),
        sample_count=len(t), sample_spacing_s=float(np.median(np.diff(t))), checks=checks,
        provenance=dict(source_id_rule="(iy*nx+ix)*layers+layer; one parcel for each transferred virgin cell/layer",
                        id_activation_substep_and_dt_match_control=wake_match, unique_activated_sources=len(ids), activated_kg=float(masses.sum()), source_upper_kg=float(masses[layer_index<5].sum()),
                        source_support_layer_kg=float(masses[layer_index>=5].sum()), directly_contacted_kg=float(masses[direct].sum()),
                        largest_source_mass_relative_error=max_source_cell_relative_error,
                        largest_per_frame_mass_residual_kg=float(max_mass_error), boundary_deposited_kg=run["mass_at_domain_boundary_kg"][-1]),
        work=dict(external_ski_work_J=run["contact_work_J"][-1], contact_kinetic_change_J=run["contact_kinetic_J"][-1],
                  external_work_definition="Solver-integrated mass times rigid contact velocity dotted with per-contact change in snow velocity; independent control disables this projection.",
                  control_work_J=baseline["contact_work_J"][-1], signed_ski_impulse_Ns=[run["impulse_"+axis+"_Ns"][-1] for axis in "xyz"],
                  central_positive_work_interval_s=[t[i0],t[i1]], max_signed_lateral_speed_m_s=vperp[i0:i1+1].max(),
                  lateral_speed_at_half_work_m_s=float(vperp[np.searchsorted(cumulative,.5*cumulative[-1])]),
                  peak_horizontal_attack_angle_deg=float(np.max(np.abs(np.rad2deg(np.arctan2(vperp[i0:i1+1],vparallel[i0:i1+1])))))),
        spray=dict(height_reference="Vertical height above the INITIAL bed at the nearest current XY cell, excludes settled tracers; threshold 0.12 m.",
                   maximum_observed_clearance_m=max_clearance, at_peak_time_s=t[peak_frame], peak_mass_above_12cm_kg=peak_high_mass,
                   directly_hit_mass_at_peak_kg=history[peak_frame]["directly_hit_high_mass_kg"],
                   mass_weighted_height_p95_at_peak_m=history[peak_frame]["active_p95_height_above_virgin_m"],
                   peak_cloud_principal_widths_m=cloud_widths,
                   principal_width_definition="For active centers above the threshold at peak mass: mass-weighted 5th to 95th percentile widths along the three covariance eigenvectors, largest-variance direction first. Describes the full cloud, not the local thickness of a single sheet.",
                   peak_effective_aerodynamic_diameter_p05_p50_p95_m=diameters,
                   diameter_definition="Twice the solver's equivalent aerodynamic radius, weighted by parcel mass; a parcel can represent numerous smaller fragments.",
                   control_peak_mass_above_12cm_kg=peak_control,
                   ever_above_12cm_kg=mass_high, redeposited_of_ever_above_12cm_kg=mass_landed,
                   seen_rising_then_descending_above_threshold_then_settled_kg=float(masses[looped].sum()),
                   first_crossing_mass_kg_per_equal_time_window=window_mass.tolist(), window_time_boundaries_s=bins.tolist(),
                   max_parcel_speed_m_s=max_speed),
        board_contact_resolution=dict(
            definition="Rigid local coordinates. Positive penetration means a parcel CENTER is inside the physical ski solid bounded by the sidecut, rocker and topsheet. Interior distances use 0.5 mm face chords, <1 micrometre chord error. Support overlap counts a 0.39*dz contact radius; points outside the solid can legitimately contact it. Counts accumulate point-samples across saved frames.",
            support_radius_m=.39*dz, support_overlap_point_samples=overlapping_samples,
            solver_microstep_position_projection_count=int(run["postproject_count"][-1]),
            solver_max_one_support_position_correction_m=float(run["max_postproject_m"][-1]),
            upper_bound_on_position_projection_gravity_energy_J=float(9.81*run["postproject_mass_distance_kg_m"][-1]),
            energy_bound_definition="Sum(m*g*norm(delta_x)) bounds the total magnitude of gravitational potential-energy changes caused by explicitly logged support-position corrections.",
            centers_inside_point_samples=embedded_samples, settled_tracer_centers_inside_samples=settled_inside_samples,
            max_centers_inside_at_one_sample=max(r['ski_center_inside_points'] for r in history),
            max_mass_inside_at_one_sample_kg=peak_inside_mass, maximum_center_penetration_m=max_penetration,
            p95_center_penetration_conditioned_on_inside_m=float(np.quantile(np.concatenate(penetrations), .95)) if penetrations else None,
            time_of_deepest_center_penetration_s=t[max_penetration_frame] if penetrations else None,
            independent_underside_bilinear_samples=tested_underboard,
            underside_samples_below_current_bed=bed_intrusions,
            lowest_signed_gap_over_current_bed_m=lowest_bed_gap,
            scope="Only retained sample times. Crossings between saved samples are not bounded by this test."),
        trail=dict(groove_depth_max_m=float(depth.max()), ridge_max_m=float(-depth.min()),
                   final_area_lowered_more_than_1cm_m2=float(np.sum(depth>.01)*h*h),
                   final_area_raised_more_than_1cm_m2=float(np.sum(depth<-.01)*h*h),
                   continuously_lowered_1cm_area_after_all_parcels_settle_m2=lasting_cut,
                   continuously_raised_1cm_area_after_all_parcels_settle_m2=lasting_bank,
                   fraction_of_final_trench_area_remaining_through_rest=lasting_cut/(np.sum(depth>.01)*h*h),
                   control_groove_max_m=float((virgin-control_surface).max()),
                   control_ridge_max_m=float((control_surface-virgin).max()),
                   strip_definition="90th percentile of depth among excavated source columns in each 20 cm X strip in central work interval.",
                   strips=strip_depth, deposited_total_kg=run["deposited_mass_kg"][-1],
                   time_all_activated_mass_at_rest_s=first_surface_at_rest if reference_surface is not None else None,
                   verified_duration_fully_at_rest_s=t[-1]-first_surface_at_rest if reference_surface is not None else 0.,
                   max_bed_change_while_all_at_rest_m=max_bed_drift if reference_surface is not None else None))
    output.mkdir(parents=True, exist_ok=True)
    with (output/"physics_audit_frames.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda a: a.item())
    (output/"physics_audit.json").write_text(data+"\n")
    print(data)
    return all(checks.values())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--event",type=Path,default=ROOT/"cache_final")
    p.add_argument("--control",type=Path,default=ROOT/"cache_control_matched")
    p.add_argument("--output",type=Path,default=ROOT/"diagnostics")
    args=p.parse_args()
    sys.exit(0 if analyze(args.event.resolve(),args.control.resolve(),args.output) else 1)
