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

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // Default 3, RGB
// PGSR: normal xyz, alpha, plane distance.
// PNFSurf: append the six independent entries xx, yy, zz, xy, xz, yz of
// the camera-space projective normal tensor.
#define NUM_ALL_MAP 11
#define BLOCK_X 16
#define BLOCK_Y 16

#endif
