# CPU-only build of Hunyuan3D's custom_rasterizer for Macs without CUDA or the Metal compiler.
# Copied from hunyuan3d-mlx 27b277e hy3dgen/texgen/custom_rasterizer; rasterizer_gpu.cu removed,
# rasterizer.h/.cpp patched so rasterize_image always runs the CPU kernel and returns on the input device.
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CppExtension
setup(name='custom_rasterizer', version='0.1+cpu', packages=find_packages(), package_dir={'': '.'},
      ext_modules=[CppExtension('custom_rasterizer_kernel', [
          'lib/custom_rasterizer_kernel/rasterizer.cpp',
          'lib/custom_rasterizer_kernel/grid_neighbor.cpp'], extra_compile_args=['-O3', '-std=c++20'])],
      cmdclass={'build_ext': BuildExtension})
