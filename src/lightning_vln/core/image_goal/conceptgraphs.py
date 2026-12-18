"""ConceptGraphs 在线实例关联的 NumPy 适配，固定到 93277a02bd89171f8121e84203121cf7af9ebb5d。

来源 https://github.com/concept-graphs/concept-graphs/tree/93277a02bd89171f8121e84203121cf7af9ebb5d/conceptgraph
utils/ious.py 的 mask_subtract_contained 保留上游实现。
slam/{mapping,utils}.py 中的点云重叠、视觉相似度、逐检测匹配和融合适配到本项目的 Instance。
utils/model_utils.py 中的批量 CLIP 裁剪仅保留图像通道。未使用真实类别或预建地图。

MIT License

Copyright (c) 2023 concept-graphs

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from pathlib import Path

import numpy as np


def mask_subtract_contained(xyxy: np.ndarray, mask: np.ndarray, th1=0.8, th2=0.7):
    '''
    Compute the containing relationship between all pair of bounding boxes.
    For each mask, subtract the mask of bounding boxes that are contained by it.

    Args:
        xyxy: (N, 4), in (x1, y1, x2, y2) format
        mask: (N, H, W), binary mask
        th1: float, threshold for computing intersection over box1
        th2: float, threshold for computing intersection over box2

    Returns:
        mask_sub: (N, H, W), binary mask
    '''
    N = xyxy.shape[0] # number of boxes

    # Get areas of each xyxy
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) # (N,)

    # Compute intersection boxes
    lt = np.maximum(xyxy[:, None, :2], xyxy[None, :, :2])  # left-top points (N, N, 2)
    rb = np.minimum(xyxy[:, None, 2:], xyxy[None, :, 2:])  # right-bottom points (N, N, 2)

    inter = (rb - lt).clip(min=0)  # intersection sizes (dx, dy), if no overlap, clamp to zero (N, N, 2)

    # Compute areas of intersection boxes
    inter_areas = inter[:, :, 0] * inter[:, :, 1] # (N, N)

    inter_over_box1 = inter_areas / areas[:, None] # (N, N)
    # inter_over_box2 = inter_areas / areas[None, :] # (N, N)
    inter_over_box2 = inter_over_box1.T # (N, N)

    # if the intersection area is smaller than th2 of the area of box1,
    # and the intersection area is larger than th1 of the area of box2,
    # then box2 is considered contained by box1
    contained = (inter_over_box1 < th2) & (inter_over_box2 > th1) # (N, N)
    contained_idx = contained.nonzero() # (num_contained, 2)

    mask_sub = mask.copy() # (N, H, W)
    # mask_sub[contained_idx[0]] = mask_sub[contained_idx[0]] & (~mask_sub[contained_idx[1]])
    for i in range(len(contained_idx[0])):
        mask_sub[contained_idx[0][i]] = mask_sub[contained_idx[0][i]] & (~mask_sub[contained_idx[1][i]])

    return mask_sub


def masks_to_labels(masks, image_size, valid):
    """SAM 的实例边界直接用于建图。像素未被任何有效掩码解释时保留为 -1。"""
    from PIL import Image

    height, width = valid.shape
    labels = np.full(valid.shape, -1, dtype=np.int32)
    kept, boxes = [], []
    for mask in masks:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != image_size[::-1]:
            raise ValueError("实例掩码应与输入 RGB 图像同尺寸")
        projected = np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST))
        y, x = np.nonzero(projected & valid)
        if len(x) < 5:
            continue
        kept.append(projected)
        boxes.append([x.min(), y.min(), x.max()+1, y.max()+1])
        if len(kept) == 32:  # 每路上限，保留分割器顺序。
            break
    if not kept:
        return labels, 0
    # 同一像素只能属于一个实体。先按上游做包含扣除，再按分割器顺序解开残余重叠。
    masks = mask_subtract_contained(np.asarray(boxes), np.stack(kept))
    count = 0
    for mask in masks:
        region = mask & valid & (labels == -1)
        if np.count_nonzero(region) >= 5:
            labels[region] = count
            count += 1
    return labels, count


def compute_overlap_matrix_2set(objects_map, objects_new):
    """上游 overlap 分支。返回旧实体 × 新检测，分母是新检测的点数，重叠不对称。

    本地每个点云最多 512 点。用 NumPy 精确计算最近点平方距离，省去 FAISS 依赖。
    采用外扩的 AABB 粗筛以兼容零厚度墙面。采样间隔随距离和点云采样率调整。
    """
    overlap = np.zeros((len(objects_map), len(objects_new)))
    if not objects_map or not objects_new:
        return overlap
    lo = np.stack([obj.points.min(axis=0) for obj in objects_map])
    hi = np.stack([obj.points.max(axis=0) for obj in objects_map])
    pitch = np.asarray([obj.pitch for obj in objects_map])
    for j, detection in enumerate(objects_new):
        points = detection.points
        radii = np.maximum(pitch, detection.pitch)
        intersects = ((points.min(axis=0) <= hi + radii[:, None]) &
                      (points.max(axis=0) >= lo - radii[:, None]))
        for i in np.flatnonzero(intersects.all(axis=1)):
            ref = objects_map[i].points
            # 平移原点，避免 NED 全局坐标很大时平方距离相减损失精度。
            p, q = points - ref[0], ref - ref[0]
            d2 = np.einsum("ij,ij->i", p, p)[:, None] + np.einsum("ij,ij->i", q, q)
            d2 -= 2 * np.einsum("ik,jk->ij", p, q)
            overlap[i, j] = np.count_nonzero(d2.min(axis=1) < radii[i]**2) / len(points)
    return overlap


def aggregate_similarities(spatial_sim, visual_sim, phys_bias):
    """ConceptGraphs 的 sim_sum 路径。"""
    return (1 + phys_bias) * spatial_sim + (1 - phys_bias) * visual_sim


def similarities(objects, detections, spatial_sim=None):
    """SAM 模式使用上游 README 的 overlap + sim_sum 与 1.2 阈值。"""
    # 两端的 features 均已做 L2 归一化。
    visual_sim = np.stack([d.features for d in detections]) @ np.stack([o.features for o in objects]).T
    if spatial_sim is None:
        spatial_sim = compute_overlap_matrix_2set(objects, detections).T
        agg_sim = aggregate_similarities(spatial_sim, visual_sim, phys_bias=0.)
        agg_sim[agg_sim < 1.2] = -np.inf
        return agg_sim
    # 无权重的 RGB-D 对照保留原有的投影重叠评分。
    return aggregate_similarities(spatial_sim, visual_sim, phys_bias=.3)


def match_detections_to_objects(agg_sim):
    """移植 merge_detections_to_objects 的逐行匹配。未匹配项由调用方创建新 ID。

    先处理支持最强的检测。同一相机内一个实体最多融合一次，跨相机仍可更新。
    """
    for i in np.argsort(-agg_sim.max(axis=1), kind="stable"):
        if agg_sim[i].max() == float("-inf"):
            continue
        j = int(agg_sim[i].argmax())
        agg_sim[:, j] = -np.inf
        yield i, j


def merge_obj2_into_obj1(obj1, obj2, sample):
    """按上游先融合点，再按两份观测的计数加权平均并归一化视觉特征。"""
    n1, n2 = obj1.observations, obj2.observations
    if not np.array_equal(obj1.points, obj2.points):
        obj1.points = sample(np.unique(np.vstack((obj1.points, obj2.points)), axis=0))
    features = (obj1.features * n1 + obj2.features * n2) / (n1 + n2)
    norm = np.linalg.norm(features)
    if norm > 0:
        obj1.features = features / norm
    obj1.observations = n1 + n2
    obj1.pitch = (obj1.pitch * n1 + obj2.pitch * n2) / (n1 + n2)
    return obj1


def openclip_encoder(checkpoint, device):
    """按上游 ViT-H-14 架构从本地加载冻结权重，禁止传网络模型标识符。"""
    path = Path(checkpoint).resolve(strict=True)
    if not path.is_file():
        raise ValueError("OpenCLIP 需要本地权重文件")
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained=str(path), device=device)
    model.eval().requires_grad_(False)

    def encode(image, boxes):
        # compute_clip_features_batched 里的 20 像素上下文，只使用图像编码器。
        crops = []
        for x0, y0, x1, y1 in boxes:
            bbox = (max(0, x0-20), max(0, y0-20), min(image.width, x1+20), min(image.height, y1+20))
            crops.append(preprocess(image.crop(bbox)))
        with torch.inference_mode():
            features = model.encode_image(torch.stack(crops).to(device))
            return features.float().cpu().numpy()

    return encode
