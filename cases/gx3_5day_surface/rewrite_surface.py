"""Merge cold/melting start paths while preserving the two physical attempts."""
from pathlib import Path

path = Path("icepack/columnphysics/icepack_therm_mushy.py")
source = path.read_text()
start = source.index("def two_stage_solver_snow(")
end = source.index("def temperature_changes_salinity(", start)
replacement = []
for snow in (True, False):
    name = "snow" if snow else "nosnow"
    melt_temperature = "jnp.zeros_like(Tsf)" if snow else "liquidus_temperature_mush_jax(zSin0[0])"
    coupling = """    first_coupled = coupled
"""
    if not snow:
        coupling += """    if semi_implicit:
        first_coupled = dict(coupled)
        delta = melt_temperature - Tsf0
        first_coupled["fsurf_cpl"] = jnp.where(
            cold_start, coupled["fsurf_cpl"],
            coupled["fsurf_cpl"] + coupled["dfsurfdTs_cpl"] * delta)
        first_coupled["flat_cpl"] = jnp.where(
            cold_start, coupled["flat_cpl"],
            coupled["flat_cpl"] + coupled["dflatdTs_cpl"] * delta)
"""
    replacement.append(f'''def two_stage_solver_{name}(Tsf, zqsn, zqin, zSin, zTin, zTsn,
                            phi, dt, hilyr, hslyr, km, ks, Iswabs,
                            Sswabs, Tbot, fswint, fswsfc, rhoa, flw,
                            potT, Qa, shcoef, lhcoef, qpond, qocn,
                            Spond, sss, q, dSdt, w, options,
                            parameters, coupled=None, picard_active=True):
    """Try the previous surface state, then retry inconsistent columns."""
    Tsf0, zqsn0, zqin0, zSin0 = Tsf, zqsn, zqin, zSin
    melt_temperature = {melt_temperature}
    tolerance = 5.0e-4
    ferrmax = 1.0e-3
    semi_implicit = bool(options["semi_implicit_Tsfc"])
    debug_diagnostics = bool(options.get("debug_model_ponds_inputs", False))
    profile_picard = bool(options.get("profile_picard", False))
    picard_axis_name = options.get("picard_axis_name")
    cold_start = Tsf0 < melt_temperature
{coupling}
    # Share the iteration loop across both starting surface states. Each column
    # keeps its own boundary condition, convergence flag and retry decision.
    first = picard_solver(
        jnp.asarray({snow}), cold_start, jnp.where(cold_start, Tsf0, melt_temperature),
        zqsn0, zqin0, zSin0, zTin, zTsn, phi,
        dt, hilyr, hslyr, km, ks, Iswabs, Sswabs,
        Tbot, fswint, fswsfc, rhoa, flw, potT, Qa,
        shcoef, lhcoef, qpond, qocn, Spond, sss, q,
        dSdt, w, semi_implicit, parameters, first_coupled,
        debug_diagnostics=debug_diagnostics, profile_picard=profile_picard,
        picard_axis_name=picard_axis_name, picard_active=picard_active)
    keep_first = jnp.where(cold_start, first[0] < melt_temperature + tolerance,
                           first[7] - first[13] < ferrmax)

    def retry(_):
        second = picard_solver(
            jnp.asarray({snow}), ~cold_start, jnp.where(cold_start, melt_temperature, Tsf0),
            zqsn0, zqin0, zSin0, zTin, zTsn, phi,
            dt, hilyr, hslyr, km, ks, Iswabs, Sswabs,
            Tbot, fswint, fswsfc, rhoa, flw, potT, Qa,
            shcoef, lhcoef, qpond, qocn, Spond, sss, q,
            dSdt, w, semi_implicit, parameters, coupled,
            debug_diagnostics=debug_diagnostics, profile_picard=profile_picard,
            picard_axis_name=picard_axis_name, picard_active=picard_active & ~keep_first)
        if profile_picard:
            second = (*second[:-2], jnp.stack((first[-2][0], second[-2][0])), second[-1])
        consistent = first[-1] & jnp.where(
            cold_start, second[7] - second[13] < ferrmax,
            second[0] < melt_temperature + tolerance)
        return second, consistent

    result, consistent = lax.cond(keep_first, lambda _: (first, jnp.asarray(True)),
                                  retry, operand=None)
    return (*result[:-1], result[-1] & consistent)


''')
path.write_text(source[:start] + "".join(replacement) + source[end:])
