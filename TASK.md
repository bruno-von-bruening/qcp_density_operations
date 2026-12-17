# Improve Iso-Density

I want to bring points closer to iso-density surface values!

## First task: use the general density evaluator on the current uniform grid

1. In [IsoDensSurf](src/qcp_density_operations/calc_IsoDensSurf/calc_IsoDensSurf.py), set `evaluate = DensityEvaluator(mol_data).evaluate` once after loading the molecule. Replace the surface-specific density call and manual slicing with `rho = evaluate(grid)`. The [general evaluator](src/qcp_density_operations/density_eval/evaluator.py) prepares the basis once and handles batching and thread settings.
2. Verify this change before introducing adaptive refinement. For the same FCHK, uniform grid, and target density, compare the pointwise densities and resulting surface against the current implementation within numerical tolerance.

## Find the surface vertices and triangles

Start with a coarse molecular density grid, then spend finer grid evaluations near the surface. Pass `evaluate` directly to the refinement function. Wherever densities are needed, call `evaluate(points)` with Cartesian coordinates in bohr. Continue to use `skimage.measure.marching_cubes` for extraction.

1. Evaluate the coarse grid and cache its densities by integer grid coordinate. Before each split, pass the vertex values and eight corner indices per cube to a generic selector. For density, the minimum and maximum corner values must inclusively bracket the target. Extend the mask by one layer of cubes sharing a lattice edge with a selected cube. This includes face neighbors.
2. At each refinement iteration, split the retained cubes into eight children each. An isolated split introduces 19 new points (12 edge midpoints, six face centers, and one cube center). Collect the unique child corners missing from the cache across all splits, convert their coordinates to bohr, and call `new_rho = evaluate(new_points)` for this iteration. Store each returned density under its grid coordinate.
3. Use the updated corner densities to select the children that bracket the target. Repeat step 2 on those children until they reach the requested final spacing. Keep the subdivision rule separate from mesh extraction so it can be tuned later. Use a common final spacing along the surface for the first implementation.
4. For the last midpoint split, pass each retained parent's cached `3 × 3 × 3` density block to marching cubes. One call yields vertices and triangle faces for all eight children. Map vertices into molecular coordinates in bohr, merge shared boundary vertices, and remap the face indices into the assembled mesh.
5. Evaluate the molecular density at the resulting vertices to measure their deviation from the target. If tighter vertex accuracy is needed, refine bracketed edge crossings against the molecular density while keeping the face connectivity.

## Optional pruning

For a point grid, use cube refinement to set the spatial resolution first. At the chosen spacing, select one of each crossed cube's 12 outer edges by the density error at its interpolated crossing. Keep that edge fixed and bisect its bracket until the measured absolute density deviation is at most 0.001 times the target density. Neighboring cubes can select the same edge and share its point. Report the number of distinct points, density evaluations, wall time, RMSD, and maximum deviation.

Only surface vertices and faces enter the output. To reduce the mesh further, simplify nearly flat patches before computing weights. Retriangulate each affected patch and preserve connectivity. Check the density at the replacement triangles' edge midpoints and centroids. Reject a change if the sampled deviation exceeds the chosen tolerance.

## Calculate vertex weights

Compute each final triangle's area in bohr² as `A = 0.5 * norm(cross(b - a, c - a))`. Add `A / 3` to each of its three vertices. The accumulated vertex weights sum to the total mesh area. Divide each weight by that total to obtain normalized weights for surface averages, and retain the total area for integration.

## Verify the result

- Compare against uniform marching cubes on the same molecule, target density, grid origin, extent, and final spacing. Record the number of distinct grid points evaluated by each method. A coarse cube can enclose an entire surface component without its corners bracketing the target, so check for missing components as well as differences in area.
- Report the maximum density deviation at vertices and separately at sampled triangle interiors. If pruning is enabled, compare those errors, the vertex count, and the area before and after pruning.
- For a closed surface, check that each mesh edge belongs to two triangles after assembly and pruning. Verify that the unnormalized weights sum to the final triangle area and the normalized weights sum to one within numerical tolerance.
