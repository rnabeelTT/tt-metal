"""DRAM capacity per chip on the group's mesh (P150x4, FABRIC_1D_RING, the group's trace region), nothing allocated."""
import os, ttnn
tr = int(os.environ.get("TRACE_REGION", "1200000000"))
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=tr)
mv = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
print({k: getattr(mv, k) for k in dir(mv) if not k.startswith("_")})
nb = mv.num_banks
for k in ("total_bytes_free_per_bank", "total_bytes_allocated_per_bank", "largest_contiguous_bytes_free_per_bank"):
    if hasattr(mv, k):
        print(f"DRAMCAP {k} x {nb} banks = {getattr(mv, k) * nb / 2**30:.3f} GiB/chip")
ttnn.close_mesh_device(mesh)
ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
