import httpx

from app.agents import DeepSeekStoryAnalysisAdapter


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
                                '{"characters":[{"name":"林岚","role":"女侦探","traits":["灰色风衣"]},'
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
    assert facts.background == "雨夜赛博城市街道"
    assert facts.core_action == "林岚追踪神秘人"
    assert facts.recommended_duration_seconds == 15
    assert facts.duration_reason.startswith("追踪")
    assert requests[0].headers["Authorization"] == "Bearer deepseek-key"
    assert str(requests[0].url) == "https://api.deepseek.com/chat/completions"
    request_body = requests[0].content.decode("utf-8")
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
