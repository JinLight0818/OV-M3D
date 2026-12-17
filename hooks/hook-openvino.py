"""Bundle the OpenVINO wheel's device plugins, frontends and plugin metadata."""

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

binaries = collect_dynamic_libs("openvino", search_patterns=["*.dll", "*.dylib", "lib*.so", "lib*.so.*"])
datas = collect_data_files("openvino", includes=["libs/*.json"]) + copy_metadata("openvino")
