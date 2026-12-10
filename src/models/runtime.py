"""Тогтмол оролттой ONNX болон OpenVINO загварын гүйцэтгэгч."""

import logging
from pathlib import Path
from threading import Lock

logger = logging.getLogger(__name__)
_core_lock = Lock()
_core_factory = None
_core = None


def get_core():
    """Загварууд OpenVINO Core-ийг дундаа нэг удаа үүсгэнэ."""
    import openvino as ov

    global _core, _core_factory
    factory = ov.Core
    with _core_lock:
        if _core_factory is not factory:
            _core = factory()
            _core_factory = factory
        return _core


class Runtime:
    """Нэг дүрс хүлээн авч, нэг гаралт буцаах сүлжээг ажиллуулна."""

    def __init__(self, config, *, on_device_changed=None):
        self.backend = config["backend"]
        self.fallback_reason = ""
        key = "ir_path" if self.backend == "openvino" else "onnx_path"
        path = Path(config[key])
        if not path.is_file():
            raise FileNotFoundError(f"{path} олдсонгүй. python -m src.models.export_openvino ажиллуулна уу.")
        if self.backend == "openvino":
            self.core = get_core()
            self._on_device_changed = on_device_changed
            self.options = {"PERFORMANCE_HINT": "LATENCY"}
            if config.get("cache_dir"):
                self.options["CACHE_DIR"] = str(config["cache_dir"])
            self.model = self.core.read_model(str(path))
            self.device = str(config.get("device", "CPU")).upper()
            if self.device not in ("CPU", "GPU", "AUTO"):
                raise ValueError("Тооцоолох төхөөрөмжид CPU, GPU эсвэл AUTO сонгоно.")
            try:
                self._compile()
            except RuntimeError as exc:
                if self.device == "CPU":
                    raise
                self._switch_to_cpu(exc)
            self.shape = tuple(self.compiled.input(0).shape)
        elif self.backend == "onnx":
            import onnxruntime as ort

            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.input = self.session.get_inputs()[0]
            self.shape = tuple(self.input.shape)
            self.device = "CPU"
        else:
            raise ValueError("Тооцооллын горим тодорхойгүй.")

    def _compile(self):
        self.compiled = self.core.compile_model(self.model, self.device, self.options)
        self.request = self.compiled.create_infer_request()
        if self.device == "AUTO":
            try:
                devices = self.compiled.get_property("EXECUTION_DEVICES")
            except (RuntimeError, TypeError):
                devices = None
            if isinstance(devices, str):
                devices = [devices]
            if devices:
                self.device = str(devices[0]).upper()

    def _switch_to_cpu(self, exc):
        self.fallback_reason = f"{type(exc).__name__}: {exc}"
        logger.warning("%s ажилласангүй. CPU рүү шилжиж байна: %s",
                       self.device, self.fallback_reason)
        self.device = "CPU"
        self._compile()
        if self._on_device_changed is not None:
            self._on_device_changed(self.device)

    def __call__(self, tensor):
        if self.backend == "onnx":
            return self.session.run(None, {self.input.name: tensor})[0]
        try:
            self.request.infer({0: tensor})
        except RuntimeError as exc:
            if self.device == "CPU":
                raise
            self._switch_to_cpu(exc)
            self.request.infer({0: tensor})
        return self.request.get_output_tensor(0).data.copy()
