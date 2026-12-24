"""CPU serving: ONNX export, encoding, the accuracy and latency checks, and the demo.

The macOS build of ONNX Runtime 1.31 has usage telemetry on by default. A session
connects to Microsoft's collector about ten seconds after it starts, and serving here
must run offline. In a controlled test only ``ORT_DISABLE_TELEMETRY``, set before
onnxruntime is first imported, stopped that connection. ``disable_telemetry_events()``
did not, and neither did setting the variable after the import. Other builds were not
tested. The setting does no harm where it means nothing.

So the setting lives here. Python runs this file before any module in this package,
and so before the imports at the top of those modules. The demo copies this file too.
"""

import os

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
