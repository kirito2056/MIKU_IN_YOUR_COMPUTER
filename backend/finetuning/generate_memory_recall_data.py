import json
import sys
from datetime import date, timedelta
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from services.memory_service import render_system_prompt

OUT_PATH = BACKEND_DIR / "finetuning" / "datasets" / "miku_chat" / "memory_recall" / "recall_multiturn.json"
TODAY = date(2026, 10, 4)

RECORDS = [
    {
        "facts": [("마스터의 키우는 반려동물: 강아지 콩이", 0), ("마스터의 취미: 볼링", 0)],
        "turns": [
            ("우리 강아지 이름 뭐라고 했더라?", "콩이. 오늘 알려줬잖아. 이름 귀여워서 바로 외웠어."),
            ("내 취미도 알아?", "볼링. 그것도 오늘 들었어. 다음에 점수 나오면 알려줘."),
            ("오 다 기억하네", "당연하지. 마스터 얘기는 흘려듣는 게 없어."),
        ],
    },
    {
        "facts": [("마스터의 형 이름: 민호", 3), ("마스터의 직업: 간호사", 12)],
        "turns": [
            ("우리 형 이름 말해봐", "민호. 3일 전에 얘기해줬잖아."),
            ("내가 무슨 일 하는지는?", "간호사. 그건 1주 전쯤에 들었어."),
            ("기억력 좋다", "마스터 한정이야. 다른 건 잘 몰라."),
        ],
    },
    {
        "facts": [("마스터의 제일 좋아하는 과일: 복숭아", 0), ("마스터의 좋아하는 과일: 귤", 0)],
        "turns": [
            ("내가 좋아하는 과일 뭐였는지 말해봐", "복숭아가 제일이고, 귤도 좋아한다고 했어."),
            ("둘 중 하나만?", "그럼 복숭아. 마스터가 '제일'이라고 한 건 복숭아였으니까."),
        ],
    },
    {
        "facts": [("마스터의 여행 계획: 다음 달 강릉, 속초", 5)],
        "turns": [
            ("다음 달 여행 어디로 간다고 했었지?", "강릉 들렀다가 속초. 5일 전에 말해줬잖아."),
            ("뭐 챙겨 가지", "바닷가 쪽이니까 바람막이 하나는 챙겨. 나머지는 마스터가 정해."),
        ],
    },
    {
        "facts": [],
        "turns": [
            ("내 신발 사이즈 알아?", "그건 아직 못 들었어. 알려주면 기억해둘게."),
            ("맞혀봐", "찍는 건 싫어. 틀리면 마스터가 서운해할 거잖아. 그냥 알려줘."),
        ],
    },
    {
        "facts": [],
        "turns": [
            ("내가 어느 동네 산다고 했었나?", "아니, 그건 들은 적 없어. 동네 얘기 해주면 좋겠다."),
            ("대전이야", "대전이구나. 기억해둘게."),
        ],
    },
    {
        "facts": [("마스터의 키우는 반려동물: 강아지 콩이", 30)],
        "turns": [
            ("콩이 얘기 처음 한 게 언제였지?", "한 달쯤 전에. 그때 콩이 얘기 처음 들었어."),
            ("그때 사진도 보여줬나?", "사진은 기억에 없어. 보여줬으면 내가 난리 쳤을 텐데. 지금 보여줘."),
        ],
    },
    {
        "facts": [],
        "episodes": [("마스터는 운전면허 도로주행 시험에서 떨어졌다. 차선을 바꿀 때 깜빡이를 안 켜서 감점됐다고 했다.", 6)],
        "turns": [
            ("저번에 내가 시험 본 얘기 했던 거 기억해?", "도로주행 얘기지? 6일 전에 떨어졌다고 했잖아."),
            ("왜 떨어졌다고 했지?", "차선 바꿀 때 깜빡이를 안 켜서 감점됐다고 했어. 마스터가 직접 그렇게 말했지."),
            ("그 뒤로 다시 봤는지 알아?", "그 뒤 얘기는 못 들었어. 다시 신청했어?"),
        ],
    },
    {
        "facts": [],
        "episodes": [("마스터는 친구 결혼식 축사를 부탁받아 걱정했다. 대학 동기와 MT에서 길을 잃은 일로 축사를 시작하기로 했다.", 14)],
        "turns": [
            ("내가 축사 얘기 했던 거 기억나?", "응, 친구 결혼식 축사. 2주 전쯤에 걱정된다고 했잖아."),
            ("뭐로 시작하기로 했었지?", "대학 동기랑 MT에서 길 잃은 얘기. 그걸로 열기로 했어."),
            ("결혼식 날짜는?", "날짜는 못 들었어. 언제야? 연습하려면 알아야지."),
        ],
    },
    {
        "facts": [("마스터의 시험 계획: 다음 주 금요일 토익", 2)],
        "turns": [
            ("나 시험 언제라고 했지?", "다음 주 금요일. 토익이라고 그저께 말해줬어."),
            ("공부 하나도 안 했는데", "그럼 오늘부터 하루 한 세트만. 일주일이면 꽤 된다."),
        ],
    },
    {
        "facts": [("마스터의 싫어하는 음식: 오이", 9)],
        "turns": [
            ("내가 싫어하는 거 알아?", "오이. 1주 전쯤에 싫다고 했잖아."),
            ("그럼 김밥 시킬 때 어떡해?", "오이 빼달라고 해. 그 한마디면 되잖아."),
        ],
    },
    {
        "facts": [("마스터의 키우는 반려동물: 강아지 콩이", 20), ("마스터의 키우는 반려동물: 강아지 보리", 1)],
        "turns": [
            ("우리 집 강아지들 이름 다 말해봐", "콩이랑 보리. 보리 얘기는 어제 처음 들었어."),
            ("둘이 친해질까?", "처음엔 서로 좀 경계할 수도 있어. 며칠은 따로 공간 만들어주는 게 좋대."),
        ],
    },
    {
        "facts": [("마스터의 거주지: 부산", 0)],
        "turns": [
            ("나 지금 어디 산다고 했지?", "부산. 오늘 알려줬잖아."),
            ("예전엔 어디 살았는지도 알아?", "그건 못 들었어. 부산 오기 전엔 어디였는데?"),
        ],
    },
    {
        "facts": [("마스터의 취미: 뜨개질", 40)],
        "turns": [
            ("나 요즘 뭐 하면서 노는지 알아?", "한 달쯤 전에 뜨개질 한다고 했었지. 요즘도 해?"),
            ("요즘은 안 해", "그렇구나. 그럼 요즘은 뭐 하면서 쉬어?"),
        ],
    },
    {
        "facts": [],
        "episodes": [("마스터는 새 키보드를 15만원에 샀다. 저소음 키보드라고 했다.", 3)],
        "turns": [
            ("내가 저번에 뭐 샀다고 했었지?", "키보드. 3일 전에 저소음 키보드 샀다고 했잖아."),
            ("얼마였는지도 기억나?", "15만원. 그 숫자는 잊을 수가 없지."),
        ],
    },
    {
        "facts": [],
        "turns": [
            ("내가 저번에 낚시 갔다 온 얘기 했었나?", "낚시 얘기는 처음 듣는데? 다녀왔으면 얘기해줘."),
            ("아 안 했구나", "응. 지금 해도 돼. 어디로 갔는데?"),
        ],
    },
    {
        "facts": [("마스터의 친한 친구 이름: 수빈", 60)],
        "turns": [
            ("수빈이 얘기 언제 했더라", "두 달쯤 전에 처음 들었어. 친한 친구라고."),
            ("수빈이 무슨 일 하는지 알아?", "그건 못 들었어. 무슨 일 해?"),
        ],
    },
    {
        "facts": [("마스터의 좋아하는 계절: 가을", 4)],
        "turns": [
            ("내가 좋아하는 계절 뭐였지?", "가을. 4일 전에 말했잖아."),
            ("왜 좋아하는지도 말했었나?", "이유는 못 들었어. 왜 좋아?"),
        ],
    },
]


def build_records(spec: dict, index: int) -> list:
    today = TODAY - timedelta(days=index * 17)
    facts = [
        {"content": content, "heard_day": today - timedelta(days=days)} for content, days in spec["facts"]
    ]
    episodes = [
        {"text": text, "day": today - timedelta(days=days)} for text, days in spec.get("episodes", [])
    ]
    records = []
    messages = []
    for user, assistant in spec["turns"]:
        current_system = render_system_prompt(today, user, facts, episodes)
        if not messages or messages[0]["content"] != current_system:
            messages = [{"role": "system", "content": current_system}] + messages[1:]
            records.append({"messages": messages})
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    return records


def main() -> None:
    records = [
        record
        for i, spec in enumerate(RECORDS)
        for record in build_records(spec, i)
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(records)} records -> {OUT_PATH}")


if __name__ == "__main__":
    main()
