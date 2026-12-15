/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#pragma once
#include <ATen/core/Tensor.h>
#include <cstdio>
#include <tuple>
#include <string>
	
std::tuple<int, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
RasterizeGaussiansCUDA(
	const at::Tensor& background,
	const at::Tensor& means3D,
    const at::Tensor& colors,
    const at::Tensor& opacity,
	const at::Tensor& scales,
	const at::Tensor& rotations,
	const float scale_modifier,
	const at::Tensor& cov3D_precomp,
	const at::Tensor& all_map,
	const at::Tensor& viewmatrix,
	const at::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const at::Tensor& sh,
	const int degree,
	const at::Tensor& campos,
	const bool prefiltered,
	const bool render_geo,
	const float trunc_sigma,
	const bool disable_trunc,
	const bool debug);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
RasterizeGaussiansBackwardCUDA(
 	const at::Tensor& background,
	const at::Tensor& all_map_pixels,
	const at::Tensor& final_colors,
	const at::Tensor& means3D,
	const at::Tensor& radii,
    const at::Tensor& colors,
	const at::Tensor& all_maps,
	const at::Tensor& scales,
	const at::Tensor& rotations,
	const float scale_modifier,
	const at::Tensor& cov3D_precomp,
	const at::Tensor& viewmatrix,
    const at::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
    const at::Tensor& dL_dout_color,
	const at::Tensor& dL_dout_all_map,
	const at::Tensor& dL_dout_plane_depth,
	const at::Tensor& sh,
	const int degree,
	const at::Tensor& campos,
	const at::Tensor& geomBuffer,
	const int R,
	const at::Tensor& binningBuffer,
	const at::Tensor& imageBuffer,
	const bool render_geo,
	const float ray_reg,
	const float trunc_sigma,
	const bool disable_trunc,
	const bool debug);
		
at::Tensor markVisible(
		at::Tensor& means3D,
		at::Tensor& viewmatrix,
		at::Tensor& projmatrix);