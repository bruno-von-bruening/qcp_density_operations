"""Cumulative multipole maps on one shared mesh."""

from time import perf_counter

from qcp_objects.objects.grids import TriangulatedSurface

from .multipole_job import load_moments


def potentials(config, mesh, source, center, cutoffs):
    # Translate once through the highest requested rank, including every lower rank.
    sites, _ = load_moments(source, list(range(max(cutoffs) + 1)), center)
    if max(cutoffs) > sites.max_rank:
        raise ValueError(f"Requested rank exceeds available rank {sites.max_rank}")
    execution = config.job_execution
    if execution.engine == "fortran":
        from .dmp import cumulative_maps
        yield from cumulative_maps(sites, mesh, cutoffs, execution.tile_size)
    else:
        for rank in sorted(cutoffs):
            mapped, _ = sites.eval_on_grid(mesh, ranks=f"max{rank}")
            yield rank, mapped


def evaluate_batch(config):
    # Preserve caller order even for interleaved sources and out-of-order cutoffs.
    start = perf_counter()
    mesh = TriangulatedSurface(config.job_targets.grid)
    groups, results = {}, []
    for index, request in enumerate(config.job_targets.batch):
        key = request.multipoles, request.expansion_center
        groups.setdefault(key, {}).setdefault(request.max_rank, []).append(index)
        results.append({"index": index, "max_rank": request.max_rank})
    shared = perf_counter() - start

    # Stream each snapshot to its own destination before advancing the running sum.
    output = config.output
    for (source, center), cutoffs in groups.items():
        start = perf_counter()
        try:
            for rank, mapped in potentials(config, mesh, source, center, cutoffs):
                for index in cutoffs[rank]:
                    item = results[index]
                    if output.store_map:
                        stem = output.filename or "multipole"
                        options = output.model_copy(update={"filename": f"{stem}-{index}"})
                        item["map"] = str(mapped.to_values_file(options.path("multipole")))
                    if output.store_statistics:
                        item["statistics"] = mapped.gen_statistical_indicators()
                    item["seconds"] = perf_counter() - start
                    start = perf_counter()
        except Exception as error:
            # A broken source does not invalidate completed maps or other sources.
            for indices in cutoffs.values():
                for index in indices:
                    if "seconds" not in results[index]:
                        results[index]["error"] = str(error)

    for item in results:
        if "seconds" not in item and "error" not in item:
            item["error"] = "Source lacks the requested rank"
    return {"shared_seconds": shared, "maps": results}
