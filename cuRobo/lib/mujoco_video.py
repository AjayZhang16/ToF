"""MuJoCo offscreen recorder：跟 viewer 相机（你在窗口里调的视角）走。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


class MujocoVideoRecorder:
    """离屏渲染写 mp4；每帧传入 MjvCamera（通常是 launch_passive 的 handle.cam）。"""

    def __init__(
        self,
        model,
        *,
        out_dir: Path | str,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
    ) -> None:
        self.model = model
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.width = max(64, int(width))
        self.height = max(64, int(height))
        self.fps = max(1.0, float(fps))
        self._renderer = None
        self._writer = None
        self._path: Path | None = None
        self._n = 0
        self.active = False

    def start(self, path: Path | str | None = None) -> Path:
        import mujoco

        self.stop()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if path is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = self.out_dir / f"mujoco_{stamp}.mp4"
        self._path = Path(path).expanduser().resolve()
        self._path.parent.mkdir(parents=True, exist_ok=True)

        # Renderer 不能超过 model 离屏缓冲；默认常见为 640×480
        glo = self.model.vis.global_
        if int(glo.offwidth) < self.width:
            glo.offwidth = self.width
        if int(glo.offheight) < self.height:
            glo.offheight = self.height

        self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        try:
            import imageio.v2 as imageio
        except ImportError as exc:  # noqa: BLE001
            self._renderer.close()
            self._renderer = None
            raise RuntimeError("需要 imageio：pip install imageio imageio-ffmpeg") from exc

        self._writer = imageio.get_writer(
            str(self._path),
            fps=self.fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
        self._n = 0
        self.active = True
        return self._path

    def grab(self, data, camera, scene_option=None) -> bool:
        """抓一帧。camera 传 viewer.cam 即可跟随你调的视角。"""
        if not self.active or self._renderer is None or self._writer is None:
            return False
        kwargs: dict[str, Any] = {"camera": camera}
        if scene_option is not None:
            kwargs["scene_option"] = scene_option
        self._renderer.update_scene(data, **kwargs)
        frame = self._renderer.render()
        self._writer.append_data(frame)
        self._n += 1
        return True

    def stop(self) -> Path | None:
        path = self._path if self._n > 0 else None
        n = self._n
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:  # noqa: BLE001
                pass
            self._writer = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:  # noqa: BLE001
                pass
            self._renderer = None
        self.active = False
        self._n = 0
        saved = path
        self._path = None
        if saved is not None:
            print(f"[record] 已保存 {saved}  ({n} 帧)")
        elif path is not None and n == 0:
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass
            print("[record] 未写入任何帧，已取消")
        return saved
