# A.R.T.I.S.T. — Developer Tips

## How the Pieces Fit Together

The system has a clear separation between four layers:

**Configuration & state** (`artist_config.py`) — `AppConfig`, `AppState`, `CharacterConfig`, `ButtonConfig`, `UserAction`, and `load_config()`. No pygame, no network calls. The single place to look when a config key is missing or a field type is wrong. `AppState.js` holds the active `pygame.joystick.Joystick` instance (or `None`) and is updated directly by `check_for_event()` when the controller connects or disconnects.

**Chat characters** (`artist_characters.py`) — `OpenAIChatCharacter`, `ClaudeChatCharacter`, and `OpenRouterChatCharacter`, plus their response wrapper classes. All three share the same single-turn interface: `get_chat_response(message) -> str`.

**Service wrappers** (`artist_speech.py`, `artist_storage.py`, `artist_moderator.py`, `audio_tools.py`) — thin, focused classes that talk to one external API or device. These generally have no business logic. `audio_tools.py` contains `AudioRecorder` and `AudioPlayer` (both built on `sounddevice`) plus `Transcriber`, which wraps the OpenAI Whisper API for speech-to-text. `artist_moderator.py` wraps the OpenAI Moderation API (`omni-moderation-latest`).

**Display & image generation** — split across two files:
- `artist_classes.py` — pygame canvas and surface rendering: `ArtistCanvas`, `StatusScreen`, `ArtistCreation`, and the module-level surface functions (`get_text_panel`, `get_qr_panel`, `draw_overlay`, `get_debug_log_surface`, `draw_hourglass_indicator`, `show_status_screen`). The shared color palette is defined at the top of the file, and all fonts load through `get_font()`.
- `artist_painters.py` — image generator classes that make network calls: `GptImage1Creator`, `FalImageCreator`. All share a `generate_image_data(prompt) -> bytes` interface.

**Application logic** (`main.py`) — the creation pipeline, event loop, factory functions (`create_painter`, `create_chat_character`), and recents persistence. At ~1510 lines it's still the largest file but now focused on orchestration.

The two factories are the single point where you'd add a new image model or LLM backend. Everything above them in the call stack is model-agnostic.

---

## Local Config Override (`config-local.json`)

`load_config()` in `artist_config.py` accepts an optional `local_path` parameter (wired to `--local-config` in `main.py`). When not supplied, it looks for `config-local.json` in the same directory as the base config file.

**Merge behavior** — `_deep_merge(base, override)` is a recursive dict merge: scalars and lists in the override replace the base value wholesale; dicts are merged recursively. This means you can override a single field inside a character config without repeating the whole block:

```json
{
  "poet": { "model": "deepseek/deepseek-v4-5" }
}
```

Lists are replaced entirely, not appended — a `welcome_lines` entry in the local file replaces the full list from `config.json`.

**Unknown-key warnings** — before merging, `_warn_unknown_local_keys()` walks the local dict and emits `logger.warning(...)` for any top-level key not in `_KNOWN_CONFIG_KEYS`, and any sub-key inside a character block not in `_KNOWN_CHARACTER_KEYS`. The unknown keys are still merged and will be silently ignored by the existing `AppConfig` constructor, but the warning makes typos visible in the log.

**Missing file behavior** — if the default `config-local.json` path doesn't exist, it is silently skipped (normal operation). If `--local-config` is given explicitly and the path doesn't exist, `load_config()` returns `None` and startup aborts with a message — same treatment as a missing `--config` file.

**`config-local.json` is gitignored** — use it for machine-specific overrides (model swaps, speech voice, local paths) that shouldn't be committed.

---

## Environment Variable Loading

API keys and other secrets are read from the environment. On startup, `main()` resolves which source to use, in priority order:

1. **`--env-file <path>`** — loads the specified file via `python-dotenv` with `override=True`, replacing any already-set variables.
2. **`.env` in the same directory as `main.py`** — loaded automatically if present and `--env-file` is not given.
3. **Existing shell environment** — used as-is when neither of the above applies.

`override=True` means the file always wins over the shell environment, which makes behavior predictable when both exist. If you want the shell to take precedence, you'd need to drop the override flag.

---

## The Three Chat Backends

Three backends are available, selected per character via the `"service"` key inside each character's config object in `config.json`. All live in `artist_characters.py` and share an identical single-turn interface: construct with `(system_prompt, model, api_key, provider_options)`, call `get_chat_response(message)`.

`OpenAIChatCharacter` uses the OpenAI SDK (`openai.chat.completions.create`). Each call sends only the system prompt and the single user message — there is no accumulated history.

`ClaudeChatCharacter` uses the Anthropic SDK (`anthropic.messages.create`). Same single-turn contract. Note the hardcoded `max_tokens=1024` — very long verses or visionary prompts could be silently truncated.

`OpenRouterChatCharacter` uses the native OpenRouter SDK (`openrouter.chat.send`). The model string is passed through verbatim (e.g. `"deepseek/deepseek-v4-5"`), so any model available on OpenRouter can be used by changing `config.json` alone. Requires `OPENROUTER_API_KEY`.

All three constructors accept `provider_options: dict | None = None`. The dict is splatted into the API call as extra kwargs. `create_chat_character(char_cfg, cfg)` passes `char_cfg.options` (the `"options"` dict from the character's config object) directly — there is no global fallback. This lets each character have different reasoning effort, temperature, or any other provider-specific parameter.

---

## Fal.ai Image Options

Two optional top-level config keys carry extra arguments for Fal.ai image models: `fal_options` (for `image_model`) and `daydream_fal_options` (for `daydream_image_model`). Both default to `{}` and `load_config()` rejects either if it is not a JSON object.

`create_painter(model, cfg, fal_options)` takes the dict as its third argument; `main()` passes `cfg.fal_options` for the user painter and `cfg.daydream_fal_options` for the daydream painter. The dict only reaches `FalImageCreator` — it is dropped for `gpt-image-1`.

`FalImageCreator.generate_image_data()` builds the request arguments as `{**options, "prompt": ..., "image_size": ...}`, so:

- Only keys present in the config are sent — there are no defaults for things like `negative_prompt`.
- `prompt` and `image_size` always win; putting them in the options dict has no effect.
- Parameter names are not validated. Each Fal.ai model has its own schema, so an option that suits one model may be ignored or rejected by another — which is why the two painters have separate dicts.

There is no fallback between the two keys: an empty or missing `daydream_fal_options` means daydreams send no extra arguments, even when `fal_options` is populated.

**Local override caveat** — because `_deep_merge()` merges dicts recursively, a `fal_options` block in `config-local.json` is merged *into* the base dict rather than replacing it. A key set in `config.json` (e.g. `negative_prompt`) cannot be removed from the local file, only overridden with another value.

---

## The Critic's Fragile Number Parser

`get_best_verse()` in [main.py:219](main.py#L219) determines the winning poem by scanning the critic's response for the first digit character:

```python
for c in critic_verdict:
    if c.isdigit():
        chosen_poem = int(c)
        break
```

This works well when the critic responds "Poem 1 is the best choice." It misbehaves if the response contains any other digit first (e.g. a year): a digit larger than `num_verses` raises `IndexError`, which fails the creation with the `composing_verse` failure reason, and `0` silently selects the last verse. Falls back to `random.choice(verses)` if no digit is found. If you enable the critic, instruct it in its system prompt to reply with only a single digit.

---

## Only Square Images Supported

`load_config()` hard-rejects any config where `img_width != img_height` ([artist_config.py:513](artist_config.py#L513)). This affects GPT Image 1 and Fal.ai models (which support non-square sizes). The code to resize a non-square image already exists in `render_creation_display()`, so lifting this restriction is primarily a config-validation change.

---

## Multiple OpenAI Clients

`GptImage1Creator` (in `artist_painters.py`), `Transcriber` (in `audio_tools.py`), `ArtistModerator` (in `artist_moderator.py`), and every `OpenAIChatCharacter` instance each creates its own `OpenAI()` client. Transcriber and moderator are always created, so every run has at least two, plus one per OpenAI-backed painter or character. `FalImageCreator` uses a `FalSyncClient` (not OpenAI) initialized with the `FAL_API_KEY` — it does not set the key as an environment variable. The README lists consolidating these as a future enhancement. It's harmless but wasteful — consolidating them would also simplify credential management.

---

## SSML Voice Features Are Wired Up but Unused

`ArtistSpeech` ([artist_speech.py:59](artist_speech.py#L59)) stores `style`, `pitch`, `rate`, and `role` as instance attributes. The SSML generator includes them if non-None. But nothing in the application ever sets them after initialization — they remain `None` for every call. If you want to give the installation a more expressive voice (whispery for daydreams, excited for user creations) the infrastructure is already there.

---

## Two Speech Backends

`speech_service` in `config.json` selects the backend — `"azure"` (default) or `"openrouter"`.

**`ArtistSpeech` (Azure)** — output format `Riff16Khz16BitMonoPcm`: a RIFF/WAV container at 16 kHz. The bytes returned by the Azure SDK include a WAV header. Every playback path strips that header via `wave.open()` / `readframes()` before handing raw PCM to `AudioPlayer`. Cache files use `.wav`. `synthesize_text()` returns WAV bytes (header included).

**`OpenRouterSpeech`** — `response_format="pcm"` requests headerless raw PCM at 24 kHz. Bytes go straight to `AudioPlayer` with no parsing step. Cache files use `.pcm`. `synthesize_text()` returns raw PCM bytes (no header).

The two `synthesize_text()` methods are therefore **not format-compatible** — Azure bytes include a WAV header, OpenRouter bytes do not. Each class's own `play_audio()` handles its own format correctly, but you cannot mix them (e.g. pass Azure output to `OpenRouterSpeech.play_audio()`).

`speech_service: "openrouter"` requires `speech_model` to also be set in `config.json` and `OPENROUTER_API_KEY` in the environment. Azure does not use `speech_model`; it uses `speech_language` and `speech_gender` (defaulting to `"en-US"` and `"Female"`) and requires `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION`.

---

## Speech Caching Key

Cache keys differ by backend:

- **Azure** — SHA256 of `language + gender + voice + text` ([artist_speech.py:134](artist_speech.py#L134)). Change the voice, language, or gender and all cached `.wav` files become unreachable.
- **OpenRouter** — SHA256 of `model + voice + text` ([artist_speech.py:207](artist_speech.py#L207)). Change the model or voice and all cached `.pcm` files become unreachable.

In both cases the old files are not deleted automatically. Clear `cache/` after changing voice parameters to avoid stale accumulation.

---

## Debug Log Path Is Hardcoded

`wait_for_action()` calls `get_debug_log_surface(log_file="artist.log", ...)` ([main.py:436](main.py#L436)) with a literal path, not from config. The logger is created with the same literal at [main.py:85](main.py#L85). If one is changed without the other, the on-screen debug view will silently show an error rather than failing obviously. Both are relative paths, so they resolve against the current working directory.

---

## Recents Are Screenshot-Based

When you browse recents with LEFT/RIGHT, the code loads the saved PNG screenshot from `output_dir` ([main.py:459](main.py#L459)) — the full canvas (image + verse baked together). The raw generated image is not stored separately. If you want to show the same creation at a different layout or aspect ratio later, it isn't possible from stored data.

---

## Emotion Chip Trigger Logic

Emotional state is updated in two ways:
- **After a user creation** — `generate_emotional_state()` runs, generating a fresh state from the last N user prompts.
- **After every `emotion_drift_interval` daydreams** — `drift_emotional_state()` runs, evolving the state based on recent daydream themes.

The counter `state.daydreams_since_user_prompt` resets to 0 on any user creation. So if users interact frequently the emotional state is purely user-driven; the drift path only activates during long idle periods.

When `enable_emotion_chip` is on and a state exists, emotion is injected into the poet's base prompt (user creations only, not daydreams), the artist's daydream prompt, and the raconteur's speech-line prompt. It is not injected into the visionary's image prompt.

---

## Joystick Hot-Plug

The controller is not required at startup. `init_joystick()` sets `state.js` to the first connected device, or `None` if none is found. From that point on, `check_for_event()` owns all joystick lifecycle transitions:

- **`JOYDEVICEADDED`** — creates a new `Joystick(event.device_index)`, initializes it, and stores it in `state.js`. Fires for controllers plugged in at any time, including after startup. On some platforms it also fires for controllers already connected when the app starts; re-initializing is harmless.
- **`JOYDEVICEREMOVED`** — clears `state.js = None`. This prevents stale `JOYAXISMOTION` events (which may briefly linger after disconnect) from being acted on.

`state.js` is used inside `check_for_event()` rather than being threaded as a parameter through `wait_for_action()`. This keeps the joystick in `AppState` where it belongs as runtime state, and avoids the need for a mutable wrapper or a changed return type on the event functions.

`js.get_button()` is only called in direct response to a `JOYBUTTONDOWN` event, which cannot fire from a disconnected device, so no exception handling around those calls is needed.

---

## Daydream Rate Limiting

Manual daydreams (pressing `d` or the `daydream_button`) are rate-limited by a sliding window: `manual_daydream_window` minutes in `config.json` (converted to seconds on load), `manual_daydream_limit` triggers ([main.py:361](main.py#L361)). When the limit is reached, a refusal line is spoken instead. Expired timestamps are cleaned up at the top of the `wait_for_action()` loop. Auto-daydreams only run between `daydream_start_hour` and `daydream_end_hour` on `daydream_iso_weekdays`. Auto-daydreams are not rate-limited in the same way — they're controlled purely by the scheduled `next_change_time`.

---

## Audio Silence Detection Known Limitations

The recorder (`AudioRecorder.record()`, [audio_tools.py:141](audio_tools.py#L141)) has two TODOs in its docstring:
- Improve silence detection (currently just peak amplitude vs. threshold)
- Trim pre-audio silence

The current approach: if peak amplitude in a chunk is below `silence_threshold` (default 2000), it counts as a silent frame. Once more than `max_silent_frames` (default 10) consecutive silent chunks are seen, recording stops. Recordings shorter than `min_frames` (default 18) chunks are treated as invalid, and `capture_user_audio()` retries up to 10 times before returning to the Ready screen. The silence threshold is not configurable from `config.json` — it's a hardcoded default on the `record()` call in `capture_user_audio()`. To tune microphone sensitivity you need to either change the default in `audio_tools.py` or pass it explicitly from the config.

---

## Output Directory Disk Space Management

`enforce_output_disk_space()` runs automatically after every creation (`save_creation_locally` → `upload_creation_to_storage` → `update_recents_and_scheduling` → `enforce_output_disk_space`). The call order matters: recents are updated first so the protected set is always current when cleanup runs.

**Thresholds** (configured in `config.json`):
- `disk_space_warn_percentage` (default 10) — cleanup triggers when free space falls below this.
- `disk_space_target_percentage` (default 20) — cleanup stops once free space reaches this.

**Protected files** — any `.png` whose `base_name` appears in `state.recents` is never deleted, preventing crashes when the user browses recents with LEFT/RIGHT.

**Deletion order** — unprotected `.png` files in `output_dir` are deleted oldest-first by mtime. The function re-checks disk usage after each deletion and stops as soon as the target is met, avoiding over-deletion.

Uses `shutil.disk_usage()` for cross-platform compatibility (Windows and Linux).

If the output directory runs out of deletable files before the target is reached, a warning is logged but no exception is raised — the drive may have other large consumers outside `output/`.

---

## Possible Enhancements

### From the README Backlog

- **Single shared OpenAI client** — pass one `OpenAI()` instance through to all consumers rather than creating one per class.
- **Better API error handling** — a failed image generation aborts the creation, and Azure upload failures are logged and skipped; neither is retried. Transient failures could benefit from simple retry with backoff.
- **Configurable microphone sensitivity** — expose `silence_threshold` and `max_silent_frames` in `config.json` and pass them to `audio_recorder.record()`.
- **Handle slow Azure uploads** — currently upload is synchronous and blocks before the display is shown. Running it in a background thread would let the creation appear on screen immediately.
- **Authenticated web access** — the HTML page uploaded to Azure is currently public. Add SAS token generation or a simple auth layer for private installations.

### Ideas from Code Review

**Per-character LLM backend** ✓ *Implemented* — each character's `config.json` object now has its own `"service"`, `"model"`, and `"options"` fields, replacing the old global `chat_service`. Roles can freely mix providers.

**Per-character provider options** ✓ *Implemented* — the global `openrouter_options` / `openai_options` / `anthropic_options` keys have been replaced by per-character `"options"` dicts inside each character's config object.

**Non-blocking pipeline** — the entire creation pipeline runs on the main thread, blocking input for 10–30+ seconds. A `threading.Thread` for the pipeline would allow ESC to abort a running generation. The main challenge is thread-safe pygame surface updates.

**Better critic output format** — use the model's structured output / JSON mode (available on both OpenAI and recent Anthropic models) to get the critic to return `{"choice": 2}` rather than scanning free text for a digit.

**Configurable `max_tokens` for Claude** — expose `max_tokens` in config or per-character, rather than the hardcoded 1024 in `ClaudeChatCharacter`. OpenAI and OpenRouter don't have this cap.

**SSML voice styles** — use the style/pitch/rate fields already wired up in `ArtistSpeech` to differentiate daydream speech from user-response speech.

**Non-square image support** — remove the `img_width == img_height` constraint in `load_config()` (`artist_config.py`), and update `ArtistCanvas.render_creation()` to lay out non-square images correctly. The resize fallback is already in place.

**Configurable audio device** — sounddevice selects the system default for both input and output. Adding a `device` param (name or index, see `sd.query_devices()`) to `AudioRecorder` and `AudioPlayer` (and exposing them in config) would help multi-sound-card setups.

**Slideshow / idle gallery mode** — a configurable option to auto-cycle through recents while idle, rather than showing a static status screen.

**Verse max length control** — add a config key for max verse lines or word count. The poet system prompt influences this, but prompt engineering alone is unreliable. A post-process trim or a function-call constraint would be more robust.
