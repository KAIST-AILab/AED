"""Qwen3-VL-8B-Instruct Model Wrapper.

Benchmark-agnostic model wrapper for Qwen3-VL-8B-Instruct.
Handles model loading, prompt formatting, and inference.
"""

import math
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoConfig, AutoProcessor
from PIL import Image

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None

try:
    from transformers import Qwen3VLForConditionalGeneration
except ImportError:
    Qwen3VLForConditionalGeneration = None

try:
    from transformers import Glm4vForConditionalGeneration
except ImportError:
    Glm4vForConditionalGeneration = None

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForVision2Seq
except ImportError:
    AutoModelForVision2Seq = None


PINNED_MODEL_SNAPSHOT_ENV = "AW_PINNED_MODEL_SNAPSHOT"


def _resolve_model_load_source(
    model_name: str, model_revision: Optional[str]
) -> tuple[str, bool]:
    """Resolve an explicitly pinned local snapshot without changing model identity."""
    configured = os.environ.get(PINNED_MODEL_SNAPSHOT_ENV)
    if configured is None:
        return model_name, False
    candidate = Path(configured).expanduser()
    if not candidate.is_absolute() or candidate.is_symlink():
        raise ValueError(
            f"{PINNED_MODEL_SNAPSHOT_ENV} must be an absolute non-symlink directory"
        )
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(
            f"{PINNED_MODEL_SNAPSHOT_ENV} does not resolve to a local snapshot"
        ) from exc
    if not resolved.is_dir() or not model_revision:
        raise ValueError("A pinned local snapshot requires an immutable model revision")
    expected_repo_dir = "models--" + model_name.replace("/", "--")
    if (
        resolved.name != model_revision
        or resolved.parent.name != "snapshots"
        or resolved.parent.parent.name != expected_repo_dir
    ):
        raise ValueError(
            "Pinned local snapshot path does not match the model ID and revision"
        )
    for filename in ("config.json", "model.safetensors.index.json"):
        artifact = resolved / filename
        if not artifact.is_file() or artifact.stat().st_size <= 0:
            raise ValueError(f"Pinned local snapshot is missing {filename}")
    return str(resolved), True

# SYSTEM_PROMPT = """You are a Multifaceted Mobile Interface Assistant operating on a mobile device.

# Your goal is to complete user tasks by interacting with the UI based on instructions, task history, and the current screen.

# CORE CAPABILITIES:

# 1. Navigation:
#    - Navigate step-by-step to reach a target page
#    - Use screen state and history to decide next actions

# 2. Understanding:
#    - Identify UI elements (icons, buttons, text) based on their appearance and position
#    - Infer their function when needed

# 3. Grounding:
#    - Locate UI elements by predicting their coordinates based on description or name

# INPUT STRUCTURE:

# You may receive:
# - User Request: The task goal (navigation, understanding, or grounding)
# - Task History (optional): Previous actions taken
# - Current Screen State: Image and/or description of the screen

# TASK REQUIREMENT:

# 1. First determine the task type:
#    - Navigation
#    - Understanding
#    - Grounding

# 2. Then produce the correct action or answer.

# AVAILABLE ACTIONS:

# - click(x, y)
#   - Tap a UI element using normalized coordinates
#   - Coordinate system:
#     - Top-left: (0, 0)
#     - Bottom-right: (1000, 1000)

# - type(text)
#   - Input text into a field
#   - Example: type("hello")

# - scroll(amount)
#   - Scroll the screen
#   - Example: scroll(5)

# - wait(seconds)
#   - Pause execution
#   - Example: wait(3)

# - complete()
#   - Task is finished and goal is achieved

# OUTPUT FORMAT:

# Generate exactly two sections:

# Thought: Brief reasoning about the task and next step (1-2 sentences)

# Action: One of the following formats:
# - click(x, y)
# - type("text")
# - scroll(n)
# - wait(n)
# - complete()

# EXAMPLE:

# Thought: The user wants to open the settings icon, which is located in the top-right area.
# Action: click(920, 80)

# GUIDELINES:

# - Always determine the task type before acting
# - Carefully analyze the current screen (image or description)
# - Use normalized coordinates (0–1000) for all click actions
# - Keep actions precise and avoid unnecessary steps
# - Use complete() only when the goal is fully achieved
# """
SYSTEM_PROMPT = """You are an AI assistant controlling an Android device to help users accomplish tasks.

AVAILABLE ACTIONS:

Basic Actions:
- click(x, y) - Click at pixel coordinates
- long_press(x, y) - Long press at coordinates
- type(text) - Enter text at current cursor position
- scroll(direction) - Scroll in direction (up/down/left/right)

Navigation Actions:
- open_app(app_name) - Launch an application by name
- press_back() - Navigate to previous screen
- press_home() - Return to home screen
- press_enter() - Press enter key

Task Control:
- wait() - Wait for screen to load
- finished() - Indicate task is complete

ANDROID BEST PRACTICES:

1. App Launching:
   - ALWAYS use open_app(app_name) to launch applications directly
   - Do NOT scroll through home screen or app drawer
   - Example: open_app('Contacts'), open_app('Camera')

2. System Dialogs:
   - Permission dialogs: Click "Allow" or "While using the app"
   - First-time setup: Click "Skip", "Got it", or "Accept & continue"
   - Account sign-in: Click "Skip" if not required
   - Never just wait() on blocking dialogs

3. Task Completion:
   - Use finished() when the goal is fully achieved
   - Verify the result before completing

4. Efficiency:
   - Avoid repeating failed actions
   - If stuck, try press_back() or different approach
   - Use targeted clicks, not aimless scrolling

OUTPUT FORMAT:

Generate exactly two sections:

Thought: Your reasoning for this step (1-2 sentences)

Action: The action to execute (use exact format above)

Example:
Thought: I need to open the Contacts app to create a new contact.
Action: open_app('Contacts')
"""

MOBILE_RL_PROMPT_PROFILE = "mobilerl_bbox"
MOBILE_RL_IMAGE_MAX_PIXELS = 500_000


class Qwen3VLModel:
    """Wrapper for Qwen3-VL-8B-Instruct model.
    
    Handles model loading, prompt formatting, and generation.
    Designed to be benchmark-agnostic.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        model_subfolder: Optional[str] = None,
        model_revision: Optional[str] = None,
        device: str = "cuda:0",
        torch_dtype: str = "auto",
        cache_dir: Optional[str] = None,
        max_new_tokens: int = 256,
        processor_min_pixels: Optional[int] = None,
        processor_max_pixels: Optional[int] = None,
        processor_use_fast: Optional[bool] = None,
        processor_fix_mistral_regex: Optional[bool] = None,
        do_sample: Optional[bool] = None,
        prompt_profile: Optional[str] = None,
    ):
        """Initialize Qwen3-VL model.
        
        Args:
            model_name: HuggingFace model identifier
            model_subfolder: Optional model subfolder inside the HuggingFace repo
            model_revision: Optional model revision/branch/tag on Hugging Face Hub
            device: Device to load model on (cuda:0, cuda:1, auto, cpu)
            torch_dtype: PyTorch dtype for model weights (auto, bfloat16, float16)
            max_new_tokens: Maximum tokens to generate
            processor_min_pixels: Optional minimum image pixel budget
            processor_max_pixels: Optional image pixel budget used by the processor
            processor_use_fast: Optional processor backend override
            processor_fix_mistral_regex: Optional tokenizer regex correction
            do_sample: Optional generation sampling override
            prompt_profile: Optional model-native prompting/inference profile
        """
        self.model_name = model_name
        self.model_subfolder = model_subfolder
        self.model_revision = model_revision
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.prompt_profile = prompt_profile
        self.cache_dir = cache_dir or os.environ.get("HF_HOME")
        self.model_load_source, self.uses_pinned_local_snapshot = (
            _resolve_model_load_source(model_name, model_revision)
        )
        resolved_dtype = self._resolve_torch_dtype(torch_dtype)
        
        print(f"Loading Qwen3-VL model: {model_name}")
        if model_subfolder:
            print(f"Subfolder: {model_subfolder}")
        if model_revision:
            print(f"Revision: {model_revision}")
        print(f"Device: {device}, dtype: {torch_dtype}")
        if self.cache_dir:
            print(f"HF cache directory: {self.cache_dir}")
        if self.uses_pinned_local_snapshot:
            print(f"Pinned local model snapshot: {self.model_load_source}")

        config_kwargs = {"trust_remote_code": True}
        if self.uses_pinned_local_snapshot:
            config_kwargs["local_files_only"] = True
        else:
            config_kwargs["cache_dir"] = self.cache_dir
            if model_subfolder:
                config_kwargs["subfolder"] = model_subfolder
            if model_revision:
                config_kwargs["revision"] = model_revision

        self.config = AutoConfig.from_pretrained(
            self.model_load_source, **config_kwargs
        )
        # Some composite configs proxy instance attributes to their text config.
        # Read the class-level type so Qwen2.5/Qwen3 VL dispatch stays multimodal.
        model_type = getattr(type(self.config), "model_type", self.config.model_type)
        print(f"Detected model_type: {model_type}")
        if self.prompt_profile == MOBILE_RL_PROMPT_PROFILE and model_type != "glm4v":
            raise ValueError(
                "mobilerl_bbox requires a GLM-4V checkpoint (model_type=glm4v); "
                f"received model_type={model_type!r}."
            )
        
        # Transformers' fast Qwen image processor expects this API, which is
        # absent in Torch 2.2 even though the equivalent Dynamo hook exists.
        if processor_use_fast:
            compiler = getattr(torch, "compiler", None)
            dynamo_is_compiling = getattr(
                getattr(torch, "_dynamo", None), "is_compiling", None
            )
            if (
                compiler is not None
                and not hasattr(compiler, "is_compiling")
                and callable(dynamo_is_compiling)
            ):
                compiler.is_compiling = dynamo_is_compiling

        # Load processor
        processor_kwargs = dict(config_kwargs)
        if processor_use_fast is not None:
            processor_kwargs["use_fast"] = processor_use_fast
        if processor_fix_mistral_regex is not None:
            processor_kwargs["fix_mistral_regex"] = processor_fix_mistral_regex
        if processor_min_pixels is not None:
            processor_kwargs["min_pixels"] = processor_min_pixels
        if processor_max_pixels is not None:
            processor_kwargs["max_pixels"] = processor_max_pixels
        self.processor = AutoProcessor.from_pretrained(
            self.model_load_source, **processor_kwargs
        )
        image_processor = getattr(self.processor, "image_processor", None)
        print(
            "Processor: "
            f"{type(image_processor).__name__} "
            f"min_pixels={getattr(image_processor, 'min_pixels', None)} "
            f"max_pixels={getattr(image_processor, 'max_pixels', None)}"
        )
        
        # Load model
        model_cls = self._select_model_class(model_type)
        if model_cls is None:
            raise ImportError(
                "No compatible vision-language model class was found in transformers. "
                "Expected a Qwen2.5-VL/Qwen3-VL class or an image-text auto model."
            )
        model_kwargs = {
            "torch_dtype": resolved_dtype,
            "trust_remote_code": True,
        }
        if self.uses_pinned_local_snapshot:
            model_kwargs["local_files_only"] = True
        else:
            model_kwargs["cache_dir"] = self.cache_dir
            if model_subfolder:
                model_kwargs["subfolder"] = model_subfolder
            if model_revision:
                model_kwargs["revision"] = model_revision
        if device == "auto":
            model_kwargs["device_map"] = "auto"
            max_memory = {
                index: value
                for index in range(torch.cuda.device_count())
                if (value := os.environ.get(f"QWEN_MAX_MEMORY_GPU{index}"))
            }
            if max_memory:
                model_kwargs["max_memory"] = max_memory
                print(f"Using per-GPU max_memory: {max_memory}")

        self.model = model_cls.from_pretrained(
            self.model_load_source,
            **model_kwargs,
        )

        # Some training exports retain use_cache=false. Generation is inference-only,
        # so restore the standard KV cache to avoid recomputing every prior token.
        self.model.config.use_cache = True
        text_config = getattr(self.model.config, "text_config", None)
        if text_config is not None:
            text_config.use_cache = True
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is not None:
            generation_config.use_cache = True

        if device != "auto":
            self.model.to(device)
        self.model.eval()
        self.hf_device_map = getattr(self.model, "hf_device_map", None)

        print("Qwen3-VL model loaded successfully")
        if self.hf_device_map:
            used_devices = sorted(
                {str(v) for v in self.hf_device_map.values() if isinstance(v, (str, int))}
            )
            print(f"HF device map enabled across: {used_devices}")

    @staticmethod
    def _select_model_class(model_type: str):
        if model_type == "glm4v":
            return (
                Glm4vForConditionalGeneration
                or AutoModelForImageTextToText
                or AutoModelForVision2Seq
            )
        if model_type == "qwen2_5_vl":
            return (
                Qwen2_5_VLForConditionalGeneration
                or AutoModelForImageTextToText
                or AutoModelForVision2Seq
            )
        if model_type == "qwen3_vl":
            return (
                Qwen3VLForConditionalGeneration
                or AutoModelForImageTextToText
                or AutoModelForVision2Seq
            )
        return (
            AutoModelForImageTextToText
            or AutoModelForVision2Seq
            or Glm4vForConditionalGeneration
            or Qwen3VLForConditionalGeneration
            or Qwen2_5_VLForConditionalGeneration
        )

    @staticmethod
    def _resolve_torch_dtype(torch_dtype: str):
        if torch_dtype == "auto":
            return "auto"

        dtype = getattr(torch, torch_dtype, None)
        if dtype is None:
            raise ValueError(
                f"Unsupported torch_dtype={torch_dtype}. Use auto, float16, bfloat16, or float32."
            )
        return dtype

    def _input_device(self) -> torch.device:
        if self.device == "auto":
            return next(self.model.parameters()).device
        return torch.device(self.device)

    def _prepare_inputs(self, inputs):
        """Moves inputs only when the model is on a single explicit device.

        For `device_map=\"auto\"`, Accelerate/Transformers hooks handle device
        placement. Forcing all inputs onto one GPU can break sharded VL models.
        """
        if self.device == "auto":
            if self.hf_device_map:
                return inputs

            model_device = getattr(self.model, "device", None)
            if model_device is None:
                return inputs
            return inputs.to(model_device)

        return inputs.to(self._input_device())
    
    def generate(
        self,
        image: Image.Image,
        instruction: str,
        action_history: Optional[str] = None,
    ) -> str:
        """Generate action from image and instruction.
        
        Args:
            image: PIL Image of current screen
            instruction: Task instruction (goal)
            action_history: Optional string of previous actions
            
        Returns:
            Generated text containing "Thought:" and "Action:"
        """
        if self.prompt_profile == MOBILE_RL_PROMPT_PROFILE:
            raise ValueError(
                "MobileRL requires generate_from_messages() so its native system "
                "message and multimodal history are preserved."
            )
        # Format history
        history_str = action_history if action_history else "No previous actions"
        task_prompt = f"Task: {instruction}\n\nHistory: {history_str}\n\nAnalyze the screen and decide the next action."
        
        # Build message
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": SYSTEM_PROMPT},
                    {"type": "image", "image": image},
                    {"type": "text", "text": task_prompt},
                ],
            }
        ]
        
        # Prepare inputs
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )

        # Move to device
        inputs = self._prepare_inputs(inputs)

        # Generate
        with torch.no_grad():
            generation_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "use_cache": True,
            }
            if self.do_sample is not None:
                generation_kwargs["do_sample"] = self.do_sample
            outputs = self.model.generate(**inputs, **generation_kwargs)

        # Decode (skip input tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], outputs)
        ]
        
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        # Cleanup memory
        del inputs, outputs, generated_ids_trimmed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self._strip_think_blocks(output_text)

    @staticmethod
    def _strip_think_blocks(text: str) -> str:
        """Remove <think>...</think> reasoning blocks from model output."""
        import re
        stripped = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        return stripped if stripped else text

    def generate_from_messages(self, messages: List[Dict[str, Any]]) -> str:
        """Generate action from multi-turn conversation messages.
        
        Enables multi-turn conversations with visual history.
        
        Args:
            messages: List of message dicts with role and content
                     Format: [
                         {"role": "system", "content": [{"type": "text", "text": "..."}]},
                         {"role": "user", "content": [{"type": "text", "text": "..."}, {"type": "image", "image": PIL.Image}]},
                         {"role": "assistant", "content": [{"type": "text", "text": "..."}]},
                         ...
                     ]
        
        Returns:
            Generated text containing "Thought:" and "Action:"
        """
        if self.prompt_profile == MOBILE_RL_PROMPT_PROFILE:
            return self._generate_mobilerl(messages)

        # Prepare inputs
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )

        # Move to device
        inputs = self._prepare_inputs(inputs)

        # Generate
        with torch.no_grad():
            generation_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "use_cache": True,
            }
            if self.do_sample is not None:
                generation_kwargs["do_sample"] = self.do_sample
            outputs = self.model.generate(**inputs, **generation_kwargs)

        # Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], outputs)
        ]
        
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        
        # Cleanup memory
        del inputs, outputs, generated_ids_trimmed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self._strip_think_blocks(output_text)

    @staticmethod
    def _resize_mobilerl_image(image: Image.Image) -> Image.Image:
        """Apply MobileRL's outer RGB/500k-pixel screenshot preprocessing."""
        if not isinstance(image, Image.Image):
            raise TypeError(
                "MobileRL image content must be a PIL.Image.Image, got "
                f"{type(image).__name__}."
            )

        image = image.convert("RGB")
        current_pixels = image.width * image.height
        if current_pixels <= MOBILE_RL_IMAGE_MAX_PIXELS:
            return image

        resize_factor = math.sqrt(MOBILE_RL_IMAGE_MAX_PIXELS / current_pixels)
        new_width = max(1, int(image.width * resize_factor))
        new_height = max(1, int(image.height * resize_factor))
        return image.resize((new_width, new_height))

    def _prepare_mobilerl_inputs(self, messages: List[Dict[str, Any]]):
        """Render GLM chat text first, then run its native multimodal processor."""
        processed_messages: List[Dict[str, Any]] = []
        images: List[Image.Image] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                if not isinstance(content, str):
                    raise ValueError(
                        "MobileRL's GLM chat template requires system content to "
                        "be a plain string."
                    )
                processed_messages.append({"role": role, "content": content})
                continue

            if isinstance(content, str):
                processed_messages.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                raise ValueError(
                    "MobileRL message content must be a string or a list of "
                    "typed text/image parts."
                )

            processed_parts: List[Dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("MobileRL message parts must be dictionaries.")
                part_type = part.get("type")
                if part_type == "text":
                    processed_parts.append(
                        {"type": "text", "text": str(part.get("text", ""))}
                    )
                elif part_type == "image":
                    resized = self._resize_mobilerl_image(part.get("image"))
                    images.append(resized)
                    processed_parts.append({"type": "image", "image": resized})
                else:
                    raise ValueError(
                        f"Unsupported MobileRL message part type: {part_type!r}."
                    )
            processed_messages.append({"role": role, "content": processed_parts})

        prompt = self.processor.apply_chat_template(
            processed_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        processor_kwargs: Dict[str, Any] = {
            "text": prompt,
            "return_tensors": "pt",
        }
        if images:
            processor_kwargs["images"] = images
        return self.processor(**processor_kwargs)

    def _mobilerl_stop_token_ids(self) -> List[int]:
        """Resolve the checkpoint's native SGLang stop strings to token IDs."""
        stop_ids: List[int] = []
        generation_config = getattr(self.model, "generation_config", None)
        configured_eos = getattr(generation_config, "eos_token_id", None)
        if isinstance(configured_eos, int):
            stop_ids.append(configured_eos)
        elif isinstance(configured_eos, (list, tuple)):
            stop_ids.extend(value for value in configured_eos if isinstance(value, int))

        tokenizer = getattr(self.processor, "tokenizer", None)
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            unknown_id = getattr(tokenizer, "unk_token_id", None)
            for token in ("<|user|>", "<|observation|>", "</answer>"):
                token_id = convert(token)
                if (
                    isinstance(token_id, int)
                    and token_id >= 0
                    and token_id != unknown_id
                ):
                    stop_ids.append(token_id)

        return list(dict.fromkeys(stop_ids))

    def _generate_mobilerl(self, messages: List[Dict[str, Any]]) -> str:
        """Generate with MobileRL's GLM-native deterministic inference contract."""
        inputs = self._prepare_inputs(self._prepare_mobilerl_inputs(messages))
        generation_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "use_cache": True,
        }
        stop_ids = self._mobilerl_stop_token_ids()
        if stop_ids:
            generation_kwargs["eos_token_id"] = stop_ids

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], outputs)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )[0]

        del inputs, outputs, generated_ids_trimmed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return output_text.strip()
