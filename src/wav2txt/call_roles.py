"""대본이 고객센터 통화인지 보고, 누가 상담원이고 누가 고객인지 가린다 (한국어).

먼저 말한 사람이 상담원이라고 보지 않는다. 고객이 먼저 말하거나 통화 중간부터 녹음된 파일도 있다.
고객센터임을 드러내는 말("고객센터입니다", "무엇을 도와드릴까요")이 있고, 상담원이 일로 하는 말이 한 사람에게만 뚜렷하고,
말이 거의 그 사람과 다른 한 사람 사이에서만 오갔을 때만 정한다. 조금이라도 헷갈리면 정하지 않는다.
틀린 이름은 이름이 없는 것보다 나쁘다.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from itertools import groupby, pairwise

from wav2txt.models import Utterance

AGENT, CUSTOMER = "상담원", "고객"

_CENTER = 3  # 고객센터임을 드러내는 말의 점수. 나머지는 병원 접수, 면접, 업체 사이의 통화에서도 흔히 하는 말이다
# (점수, 상담원이 하는 말). 점수가 높은 것부터. 같은 말을 되풀이해도 한 번만 센다
_AGENT_SAYS = tuple(
    (score, re.compile(pattern))
    for score, pattern in (
        (_CENTER, r"(?:무엇을|뭘|어떻게|어떤 ?(?:걸|것을|부분을?|문의))[^.?!]{0,8}도와 ?드릴까요"),
        (_CENTER, r"(?:고객 ?(?:지원|만족|상담)? ?(?:센터|실)|상담 ?(?:센터|실)|콜센터)[^.?!]{0,12}(?:입니다|이에요|예요)|상담(?:원|사) [^.?!]{1,8}입니다"),
        (2, r"^(?:네,? ?|예,? ?|여보세요\??,? ?)?(?:감사합니다|안녕하세요|안녕하십니까|반갑습니다)[^\n]{0,25}입니다"),
        (2, r"(?:^|[.?!,] ?|네 |예 |아 )고객님"),
        (2, r"(?:확인|안내|접수|처리|조회|도와|연결|취소|변경|등록|신청|발송|예약|전달)(?:해|을|를)? ?드(?:리겠|리도록|릴게요)"),
        (2, r"(?:성함|성명|생년월일|연락처|전화 ?번호|주문 ?번호|주소|아이디|학교명|업체명|상호)[^.?!]{0,12}(?:어떻게 ?되|말씀해 ?주|불러 ?주|부탁)"),
        (1, r"전화 ?주셔서|문의 ?주셔서|기다려 ?주셔서"),
        (1, r"잠시만 ?기다려 ?주|잠시만요,? ?확인"),
        (1, r"(?:더|다른|추가로?) ?(?:궁금|문의|필요|도와)[^.?!]{0,12}(?:신가요|실까요|세요|십니까|으신)"),
        (1, r"불편을? ?(?:드려|끼쳐)|불편하셨"),
        (1, r"(?:좋은|즐거운|행복한|편안한) ?(?:하루|오후|저녁|주말|시간)[^.?!]{0,6}(?:되세요|보내세요|되십시오|되시)"),
        (1, r"(?:하시면|주시면|누르시면|들어가시면|가시면) ?(?:됩니다|되세요|되십니다|되시고|돼요|되실)"),
    )
)
_ENOUGH = 4  # 상담원으로 볼 점수. 가장 센 말 하나로는 모자라, 적어도 두 가지 말이 있어야 한다
_CLEAR = 3  # 다른 사람보다 이만큼은 높아야 한다
_BETWEEN_TWO = 0.75  # 말이 오간 횟수 가운데 이만큼은 상담원과 고객 사이여야 한다


def _agent_scores(lines: Sequence[str]) -> list[int]:
    """한 사람이 한 상담원 말들의 점수. 겹치는 자리는 한 번만 센다('안녕하세요, ○○ 고객센터입니다'는 한 가지 말이다)."""
    taken: list[tuple[int, int, int]] = []  # 이미 센 자리: (줄, 시작, 끝)
    scores = []
    for score, says in _AGENT_SAYS:
        for spot in ((i, *m.span()) for i, line in enumerate(lines) for m in says.finditer(line)):
            if not any(spot[0] == i and spot[1] < end and start < spot[2] for i, start, end in taken):
                taken.append(spot)
                scores.append(score)
                break
    return scores


def _conversation(speakers: Sequence[str]) -> list[str]:
    """말한 차례대로 적은 화자들. 이어진 줄은 한 차례로 보고, 한 차례만 말한 사람(안내 음성, 스쳐 간 목소리)은 뺀다."""
    turns = [who for who, _ in groupby(speakers)]
    count = Counter(turns)
    return [who for who, _ in groupby(who for who in turns if count[who] > 1)]


def call_roles(utterances: Sequence[Utterance]) -> dict[str, str]:
    """고객센터 통화면 {화자 이름: '상담원' 또는 '고객'}, 아니거나 확실하지 않으면 빈 사전.

    스쳐 간 제삼자와 녹음 안내 음성은 사전에 넣지 않는다(이름을 그대로 둔다).
    """
    turns = _conversation([u.speaker for u in utterances])
    exchanges = Counter(frozenset(pair) for pair in pairwise(turns))
    if not exchanges:
        return {}
    said = {who: _agent_scores([u.text for u in utterances if u.speaker == who]) for who in dict.fromkeys(turns)}
    agent, runner_up = sorted(said, key=lambda who: -sum(said[who]))[:2]
    if _CENTER not in said[agent] or sum(said[agent]) < _ENOUGH or sum(said[agent]) - sum(said[runner_up]) < _CLEAR:
        return {}
    # 연결받은 둘째 상담원이나 함께 말하는 다른 고객이 있으면 누가 고객인지 확실하지 않다
    pair, times = exchanges.most_common(1)[0]
    if agent not in pair or times < _BETWEEN_TWO * exchanges.total():
        return {}
    (customer,) = pair - {agent}
    return {agent: AGENT, customer: CUSTOMER}
