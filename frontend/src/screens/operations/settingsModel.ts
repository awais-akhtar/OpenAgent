export const settingsTabs = ["Appearance", "Models & providers", "Privacy", "Notifications", "Data & backups", "Advanced"];

export type ThemeChoice = "light" | "dark" | "system";

export type RuntimeSettings = Record<string, string | number>;

export type BackupRecord = { name?: string; path?: string; size_bytes?: number; manifest?: Record<string, unknown>; entry_count?: number };

export type SettingsNotification = { id?: string; title?: string; body?: string; level?: string; created_at?: string; read_at?: string | null; task_id?: string };

export type SettingsPreference = { key?: string; value?: unknown; updated_at?: string };

export const notificationPreferences = [
  { key: "task_completion", label: "Task completion", defaultValue: true },
  { key: "approval_requests", label: "Approval requests", defaultValue: true },
  { key: "automation_failures", label: "Automation failures", defaultValue: true },
  { key: "release_notes", label: "Release notes", defaultValue: false },
  { key: "desktop_reminders", label: "Show calendar reminders as Windows desktop notifications (stays on this PC)", defaultValue: false },
] as const;

export const runtimeFields = [
  ["chat_model", "Chat model"], ["code_model", "Code model"], ["research_model", "Research model"],
  ["voice_model", "Voice model"], ["ollama_url", "Ollama URL"], ["ollama_model", "Ollama model"],
  ["llamacpp_url", "llama.cpp URL"], ["llamacpp_model", "llama.cpp model"],
  ["quantization_mode", "Quantization mode"], ["target_ram_gb", "Target RAM (GB)"],
  ["model_timeout_seconds", "Model timeout (seconds)"],
  ["openvino_model_dir", "OpenVINO CPU model directory"], ["openvino_device", "OpenVINO device (CPU only)"],
  ["openvino_model_id", "OpenVINO model ID"], ["olmoe_model_dir", "OLMoE model directory"],
  ["olmoe_manifest", "OLMoE manifest"], ["olmoe_native_library", "OLMoE native CPU library"],
  ["olmoe_expert_cache_gb", "OLMoE expert cache (GB)"], ["olmoe_context", "OLMoE context tokens"],
  ["olmoe_native_max_resident_bytes", "OLMoE native resident budget (bytes)"],
  ["olmoe_native_max_edge_resident_bytes", "OLMoE edge resident budget (bytes)"],
  ["olmoe_native_max_transfer_bytes", "OLMoE native transfer budget (bytes)"],
  ["olmoe_native_max_staging_bytes", "OLMoE native staging budget (bytes)"],
  ["olmoe_native_max_conversion_bytes", "OLMoE native conversion budget (bytes)"],
  ["olmoe_io_mode", "OLMoE I/O mode"], ["olmoe_prefetch_workers", "OLMoE prefetch workers"],
  ["olmoe_prefetch_depth", "OLMoE prefetch depth"], ["olmoe_storage_roots", "OLMoE storage roots"],
  ["olmoe_accelerator_cache_gb", "OLMoE accelerator cache (unsupported in CPU scope)"],
] as const;
