# Start the solved Hermes/Qwen4 top24 server configuration.
# Stop any previous qwen4_top24_server.py process first.
Set-Location C:\looped
& C:\looped\.venv-rocm\Scripts\python.exe -u C:\looped\servers\qwen4_top24_server.py `
  --port 8091 `
  --adapters C:\looped\results\qwen4_core\top24_multitool_lora_v2_adapters.pt `
  --compact-after-tool-result `
  --canonicalize-tool-names
