import numpy as np
def resize_nearest(image, new_H, new_W):
    H, W, C = image.shape

    row_idx = np.floor(np.arange(new_H) * H / new_H).astype(np.int64)
    row_idx = np.clip(row_idx, 0, H - 1)

    col_idx = np.floor(np.arange(new_W) * W / new_W).astype(np.int64)
    col_idx = np.clip(col_idx, 0, W - 1)

    # 先按行取，再按列取，等价于 image[np.ix_(row_idx, col_idx)]
    resized = image[row_idx][:, col_idx, :]   # (new_H, new_W, C)
    return resized

def tile_image(image, tile_size, max_tiles):
    """
    Tile an image into (n_tiles, T, T, C) with an aspect-ratio preserving canvas.

    Args:
        image: array-like of shape (H, W, C)
        tile_size: int, side length T of each square tile
        max_tiles: int, maximum allowed n_h * n_w

    Returns:
        Nested list of shape (n_h*n_w, T, T, C).
    """
    image = np.asarray(image)   # 统一转成 ndarray
    H, W, C = image.shape
    n_h=1
    n_w=1
    mindif=abs(1-H/W)
    nowh=1
    noww=1
    
    while True:
        if nowh*W>noww*H:
            noww+=1
        elif nowh*W<noww*H:
            nowh+=1
        else:
            break 
        if nowh*noww>max_tiles:
            break 
        t=abs(nowh/noww-H/W)
        if t<mindif:
            n_h=nowh
            n_w=noww
            mindif=t 
    image=resize_nearest(image,n_h*tile_size,n_w*tile_size)
    tiles = image.reshape(n_h, tile_size, n_w, tile_size, C)
    tiles = tiles.transpose(0, 2, 1, 3, 4).reshape(n_h * n_w, tile_size, tile_size, C)
    return tiles.tolist()


