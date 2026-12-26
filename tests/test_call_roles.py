"""고객센터 통화에서 상담원과 고객을 가리는 규칙. 대화는 모두 지어낸 것이다."""

import pytest

from wav2txt.call_roles import call_roles
from wav2txt.models import Utterance


def talk(*rows: tuple[int, str]) -> list[Utterance]:
    return [Utterance(f"화자{who}", float(i * 3), float(i * 3 + 2), text) for i, (who, text) in enumerate(rows)]


AGENT_FIRST = talk(
    (1, "안녕하세요. 푸른가구 고객센터입니다. 무엇을 도와드릴까요?"),
    (2, "네, 의자를 주문했는데 색이 다르게 와서요."),
    (1, "불편을 드려 죄송합니다. 주문하신 분 성함이 어떻게 되세요?"),
    (2, "박하늘이요."),
    (1, "네, 주문 내역을 찾고 있습니다. 잠시만 기다려 주세요."),
    (2, "네."),
)


def test_agent_who_greets_first():
    assert call_roles(AGENT_FIRST) == {"화자1": "상담원", "화자2": "고객"}


def test_customer_who_speaks_first():
    said = talk(
        (1, "여보세요? 거기 정수기 회사죠?"),
        (2, "네, 맑은샘 고객센터입니다. 무엇을 도와드릴까요?"),
        (1, "물이 안 나와서요."),
        (2, "네, 고객님. 바로 접수해 드리겠습니다."),
        (1, "감사합니다."),
    )
    assert call_roles(said) == {"화자1": "고객", "화자2": "상담원"}


def test_polite_words_alone_do_not_make_a_call_center():
    # 인사말 없이 중간부터 녹음된 통화. 다른 일터의 말과 가릴 수 없어 정하지 않는다
    said = talk(
        (1, "그래서 어제부터 계속 안 된다니까요."),
        (2, "네, 고객님. 많이 불편하셨겠습니다. 등록하신 전화번호가 어떻게 되실까요?"),
        (1, "제 번호로 되어 있을 거예요."),
        (2, "확인해 드리겠습니다. 잠시만 기다려 주시겠어요?"),
        (1, "네."),
    )
    assert call_roles(said) == {}


def test_recording_that_starts_after_the_greeting_but_names_the_agent():
    said = talk(
        (1, "그래서 어제부터 계속 안 된다니까요."),
        (2, "네, 고객님. 확인해 드리겠습니다."),
        (1, "얼마나 걸려요?"),
        (2, "오늘 안에 다시 전화드리겠습니다. 저는 상담사 이정입니다."),
        (1, "네."),
    )
    assert call_roles(said) == {"화자1": "고객", "화자2": "상담원"}


@pytest.mark.parametrize(
    "said",
    [
        pytest.param([], id="말이 없음"),
        pytest.param(talk((1, "고객센터입니다. 무엇을 도와드릴까요?"), (1, "여보세요? 고객님?")), id="한 사람뿐"),
        pytest.param(
            talk((1, "토요일에 뭐 해?"), (2, "집에 있지. 왜?"), (1, "영화 보러 갈래?"), (2, "좋아, 잠시만 기다려. 표 확인해 볼게.")),
            id="친구 사이",
        ),
        pytest.param(
            talk(
                (1, "이번 분기에는 고객센터 응대를 고치려고 합니다."),
                (2, "상담원이 고객님께 다시 전화하는 일이 많죠."),
                (3, "안내 문구를 바꾸면 어떨까요?"),
                (1, "좋습니다. 고객님 입장에서 다시 써 보죠."),
                (2, "네, 제가 정리하겠습니다."),
            ),
            id="고객센터를 이야기하는 회의",
        ),
        pytest.param(
            talk(
                (1, "네, 고객센터입니다. 무엇을 도와드릴까요?"),
                (2, "네, 고객센터입니다. 무엇을 도와드릴까요?"),
                (1, "고객님, 확인해 드리겠습니다."),
                (2, "고객님, 확인해 드리겠습니다."),
            ),
            id="두 사람 다 상담원 말투",
        ),
        pytest.param(
            talk(
                (1, "안녕하세요, 고객지원팀 김정우입니다."),
                (2, "네, 반갑습니다."),
                (1, "이번 분기 예산을 먼저 보죠."),
                (2, "자료 화면에 띄울게요."),
            ),
            id="부서만 소개한 회의",
        ),
        pytest.param(
            talk(
                (1, "안녕하세요. 맑은샘 고객센터입니다."),
                (2, "네, 반갑습니다."),
                (1, "이번 분기 예산을 먼저 보죠."),
                (2, "자료 화면에 띄울게요."),
            ),
            id="소개 한마디는 한 가지 말로만 센다",
        ),
        pytest.param(
            talk(
                (1, "네, 말씀하세요."),
                (2, "안녕하세요, 푸른가구 고객지원팀 김정우입니다. 계정이 잠겨서요."),
                (1, "언제부터 그러셨어요?"),
                (2, "어제부터요. 화면은 제가 전달해 드릴게요."),
            ),
            id="고객이 자기 부서를 밝힘",
        ),
        pytest.param(
            talk(
                (1, "안녕하세요. 성함이 어떻게 되세요?"),
                (2, "김하늘이요."),
                (1, "접수해 드릴게요. 잠시만 기다려 주세요."),
                (2, "네."),
            ),
            id="병원 접수",
        ),
        pytest.param(
            talk(
                (1, "안녕하세요, 면접관 이정입니다. 성함 말씀해 주세요."),
                (2, "박하늘입니다."),
                (1, "앞에 앉으시면 됩니다. 결과는 안내해 드리겠습니다."),
                (2, "네."),
            ),
            id="면접",
        ),
        pytest.param(
            talk(
                (1, "그건 제가 한번 볼게요."),
                (2, "안녕하세요, 푸른초등학교 행정실입니다. 견적 때문에요."),
                (1, "네, 어느 건이실까요?"),
                (2, "담당자 연락처 불러 주세요. 서류는 제가 전달해 드릴게요."),
                (1, "네네, 알겠습니다."),
            ),
            id="업체에 전화한 학교",
        ),
        pytest.param(
            [Utterance("화자 미확인", u.start, u.end, u.text) for u in AGENT_FIRST], id="화자를 나누지 못함"
        ),
    ],
)
def test_unsure_talks_keep_their_names(said):
    assert call_roles(said) == {}


def test_a_passing_third_voice_keeps_its_name():
    said = [*AGENT_FIRST, Utterance("화자3", 30.0, 31.0, "여기 서류요.")]
    assert call_roles(said) == {"화자1": "상담원", "화자2": "고객"}


def test_recorded_announcement_is_not_the_agent():
    said = [Utterance("화자9", 0.0, 0.5, "고객님의 통화는 녹음됩니다. 상담원을 연결해 드리겠습니다."), *AGENT_FIRST]
    assert call_roles(said) == {"화자1": "상담원", "화자2": "고객"}


def test_announcement_split_into_two_lines_is_not_the_agent():
    # 안내 도중 오래 쉬면 한 사람의 말이 두 줄로 나뉜다(split_long_utterances)
    said = [
        Utterance("화자9", 0.0, 0.3, "안녕하세요. 푸른가구 고객센터입니다. 상담원을 연결해 드리겠습니다."),
        Utterance("화자9", 0.4, 0.6, "통화는 녹음됩니다. 잠시만 기다려 주세요."),
        *AGENT_FIRST,
    ]
    assert call_roles(said) == {"화자1": "상담원", "화자2": "고객"}


def test_agent_is_not_the_customer_of_a_repeated_announcement():
    said = talk(
        (3, "푸른가구 고객센터입니다. 상담원을 연결해 드리겠습니다."),
        (2, "여보세요?"),
        (3, "통화량이 많습니다. 잠시만 기다려 주세요."),
        (1, "네, 말씀하세요."),
        (2, "의자 색이 달라요."),
        (1, "주문 내역을 찾아보고 있는데 화면이 늦게 뜨네요. 그동안 사진을 한 장 보내 주실 수 있을까요?"),
        (2, "네."),
        (1, "그럼 바꾸고 싶은 색을 알려 주시면 제가 적어 두겠습니다."),
        (2, "흰색이요."),
    )
    assert call_roles(said) == {}


def test_second_agent_after_a_transfer_is_not_the_customer():
    said = talk(
        (1, "푸른가구 고객센터입니다. 무엇을 도와드릴까요?"),
        (2, "로그인이 안 돼요."),
        (1, "담당자에게 연결해 드리겠습니다."),
        (3, "전화 바꿨습니다. 설정을 열고 비밀번호를 다시 넣어 보시고 그래도 안 되면 앱을 지웠다가 다시 까세요."),
        (2, "네."),
        (3, "다 되면 화면에 이름이 보일 거예요. 안 보이면 껐다 켜 보시고요."),
        (2, "네."),
    )
    assert call_roles(said) == {}


def test_two_customers_are_not_guessed():
    # 고객 쪽에서 두 사람이 비슷하게 말하면 누가 고객인지 정하지 않는다
    said = talk(
        (1, "안녕하세요. 푸른가구 고객센터입니다. 무엇을 도와드릴까요?"),
        (2, "책상 다리가 흔들려서 전화했어요."),
        (3, "제가 조립했는데 나사가 모자랐어요."),
        (1, "고객님, 확인해 드리겠습니다."),
        (2, "언제쯤 받을 수 있어요?"),
        (3, "주말에는 집에 없어요."),
    )
    assert call_roles(said) == {}
