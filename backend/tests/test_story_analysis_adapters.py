import httpx

from app.agents import (
    DeepSeekStoryAnalysisAdapter,
    OpenAIStoryAnalysisAdapter,
    build_story_analysis_adapter_from_env,
)


def test_deepseek_story_analysis_adapter_parses_model_duration() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"events":[{"event_id":"event_001","order":1,'
                                '"summary":"林岚进入雨夜赛博城市街道","characters":["林岚"],'
                                '"location":"雨夜赛博城市街道","action":"进入场景"}],'
                                '"characters":[{"name":"林岚","role":"女侦探","traits":["灰色风衣"]},'
                                '{"name":"神秘人","role":"神秘人","traits":["银色面具"]}],'
                                '"background":"雨夜赛博城市街道","time_of_day":"雨夜","weather":"雨",'
                                '"mood":"悬疑危险","core_action":"林岚追踪神秘人",'
                                '"visual_style":"cinematic cyberpunk",'
                                '"recommended_duration_seconds":18,'
                                '"duration_reason":"追踪、发现目标、继续追击需要三个镜头。"}'
                            )
                        }
                    }
                ]
            },
        )

    adapter = DeepSeekStoryAnalysisAdapter(
        api_key="deepseek-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    facts = adapter.analyze("雨夜赛博城市里，林岚追踪神秘人。")

    assert facts.characters[0].name == "林岚"
    assert facts.events[0].event_id == "event_001"
    assert facts.events[0].action == "进入场景"
    assert facts.background == "雨夜赛博城市街道"
    assert facts.core_action == "林岚追踪神秘人"
    assert facts.recommended_duration_seconds == 15
    assert facts.duration_reason.startswith("追踪")
    assert requests[0].headers["Authorization"] == "Bearer deepseek-key"
    assert str(requests[0].url) == "https://api.deepseek.com/chat/completions"
    request_body = requests[0].content.decode("utf-8")
    assert "events" in request_body
    assert "3 到 15 秒" in request_body
    assert "单句短提示词通常推荐 6 到 10 秒" in request_body


def test_story_analysis_limits_duration_and_keeps_two_main_characters() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"characters":[{"name":"林岚","role":"女侦探","traits":["灰色风衣"]},'
                                '{"name":"神秘人","role":"神秘人","traits":["银色面具"]},'
                                '{"name":"无人机","role":"道具","traits":["飞行"]},'
                                '{"name":"路人","role":"群众","traits":["背景"]}],'
                                '"background":"雨夜赛博城市街道","time_of_day":"雨夜","weather":"雨",'
                                '"mood":"悬疑危险","core_action":"林岚追踪神秘人",'
                                '"visual_style":"cinematic cyberpunk",'
                                '"recommended_duration_seconds":96,'
                                '"duration_reason":"模型错误地规划成长视频。"}'
                            )
                        }
                    }
                ]
            },
        )

    adapter = DeepSeekStoryAnalysisAdapter(
        api_key="deepseek-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_duration_seconds=30,
    )

    facts = adapter.analyze("黄昏的赛博城市里，女侦探林岚追踪一个戴银色面具的神秘人。")

    assert [character.name for character in facts.characters] == ["林岚", "神秘人"]
    assert facts.recommended_duration_seconds == 30


def test_openai_story_analysis_adapter_parses_chat_completion() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"events":[{"event_id":"event_001","order":1,'
                                '"summary":"艾拉穿过森林","characters":["艾拉"],'
                                '"location":"月光森林","action":"寻找遗迹"}],'
                                '"characters":[{"name":"艾拉","role":"精灵弓手","traits":["长弓"]}],'
                                '"background":"月光森林","time_of_day":"夜晚","weather":"薄雾",'
                                '"mood":"奇幻紧张","core_action":"艾拉穿过森林寻找遗迹",'
                                '"visual_style":"cinematic fantasy",'
                                '"recommended_duration_seconds":9,'
                                '"duration_reason":"单角色穿越森林适合三镜头短视频。"}'
                            )
                        }
                    }
                ]
            },
        )

    adapter = OpenAIStoryAnalysisAdapter(
        api_key="openai-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    facts = adapter.analyze("夜晚的月光森林里，精灵弓手艾拉寻找古老遗迹。")

    assert facts.characters[0].name == "艾拉"
    assert facts.events[0].summary == "艾拉穿过森林"
    assert facts.background == "月光森林"
    assert facts.visual_style == "cinematic fantasy"
    assert facts.recommended_duration_seconds == 9
    assert requests[0].headers["Authorization"] == "Bearer openai-key"
    assert str(requests[0].url) == "https://api.openai.com/v1/chat/completions"
    request_body = requests[0].content.decode("utf-8")
    assert '"model":"gpt-4.1-mini"' in request_body
    assert "只返回 JSON" in request_body


def test_openai_story_analysis_adapter_reports_missing_choices() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"message": "relay returned no choices"}})

    adapter = OpenAIStoryAnalysisAdapter(
        api_key="openai-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    try:
        adapter.analyze("夜晚的月光森林里，精灵弓手艾拉寻找古老遗迹。")
    except Exception as exc:
        assert exc.__class__.__name__ == "UpstreamStoryAnalysisError"
        assert "did not include choices" in str(exc)
        assert "relay returned no choices" in str(exc)
    else:
        raise AssertionError("expected UpstreamStoryAnalysisError")


def test_build_story_analysis_adapter_from_env_supports_openai(monkeypatch) -> None:
    monkeypatch.setenv("STORY_ANALYSIS_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.example.com/v1")
    monkeypatch.setenv("OPENAI_STORY_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("STORY_ANALYSIS_MAX_DURATION_SECONDS", "20")

    adapter = build_story_analysis_adapter_from_env()

    assert isinstance(adapter, OpenAIStoryAnalysisAdapter)
    assert adapter.api_key == "openai-key"
    assert adapter.base_url == "https://relay.example.com/v1"
    assert adapter.model_name == "gpt-4.1-mini"
    assert adapter.max_duration_seconds == 20
