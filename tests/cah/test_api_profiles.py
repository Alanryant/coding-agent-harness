import yaml

from cah import freehand, models

CFG = yaml.safe_load(open("src/cah/configs/agent.yaml"))


def test_qwen_profile_keeps_sampling_and_pins_provider():
    m = models.model_config(CFG, "or-qwen")
    assert m["model_name"] == "qwen/qwen3-coder-30b-a3b-instruct"
    kw = m["model_kwargs"]
    assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["max_tokens"]) == (0.7, 0.8, 20, 4096)
    assert kw["provider"] == {"order": ["SiliconFlow"], "allow_fallbacks": False}
    assert "api_base" not in kw and "reasoning" not in kw
    assert m["observation_template"] == CFG["model"]["observation_template"]


def test_opus_profile_uses_high_effort_and_cache_marks():
    m = models.model_config(CFG, "or-opus")
    assert m["model_kwargs"]["reasoning"] == {"effort": "high"}
    assert m["set_cache_control"] == "default_end"


def test_local_profile_is_untouched():
    assert models.model_config(CFG, "local") is CFG["model"]


def test_freehand_config_matches_harbor_transport_and_hides_key():
    c = freehand.make_config("or-qwen", max_turns=100, max_cost_usd=None)
    assert (c["stream"], c["prompt_cache_key"], c["auth"]) == (False, False, "api_key")
    assert c["provider"] == "openai-chat" and c["api_base"] == "https://openrouter.ai/api/v1"
    assert c["workdir"] == "/testbed" and c["max_turns"] == 100
    assert c["request_extra"]["top_k"] == 20 and c["request_extra"]["usage"] == {"include": True}
    assert c["shell_environment_policy"] == {"exclude": ["OPENROUTER_API_KEY"]}
    assert c["reasoning_effort"] is None
    # untouched runtime defaults
    assert c["bash_timeout_s"] == 120 and c["tool_output_max_chars"] == 40000 and c["status_line"] is True
    assert c["compaction"]["enabled"] is False


def test_freehand_task_statement():
    t = freehand.TASK.format(problem="X breaks")
    assert "<issue_description>\nX breaks\n</issue_description>" in t
    assert "git diff against the original commit" in t
