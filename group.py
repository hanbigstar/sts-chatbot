"""AI와 사회 토론방: 질문을 구체화하고, 근거를 보고, 이해관계자 AI와 토론해 내 결론을 내린다.

1단계(내 주장과 근거 정하기): 질문 구체화 → 근거 살펴보기 → 논증 카드 채우기 (툴민 모형)
2단계(토론하고 결론 내기): 쟁점 확인 → 카드를 한 칸씩 반박하고 답하기 → 카드를 고쳐 결론 (화용변증론)
고칠 때는 COMMON_RULES(두 단계의 공통 원칙), *_RULES(단계별 AI 지침), CARD(논증 카드의 칸),
ENOUGH(근거가 충분하다고 보는 개수), CRITERIA(이해관계자 선정 기준)를 본다.
실행: streamlit run group.py
"""

import base64
import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import httpx2
import streamlit as st
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

TITLE = "AI와 사회 토론방"
HEADLINE = "AI가 사회에 끼치는 영향,<br>결론은 내가 정해요"
SUBTITLE = "궁금한 것을 던지면 질문을 함께 좁히고, 근거를 본 뒤 토론해요."
STARTERS = [
    "AI가 사회에 끼치는 영향은?",
    "자율주행 택시가 일자리에 미치는 영향은?",
    "채용 합격을 AI가 정해도 될까?",
]
STEPS = ["질문 구체화", "근거와 내 주장", "이해관계자 토론", "주장 다듬기", "최종 결론"]
FIRST_STEPS = 2  # 앞의 두 순서가 1단계, 나머지가 2단계다.
STAGES = {"question": 0, "evidence": 1, "setup": 2, "debate": 2, "revise": 3, "done": 4}

# 이해관계자 선정 기준
CRITERIA = {
    "직접적 영향": "정책 결정으로 직접적인 이익이나 피해를 받는가?",
    "전문성": "과학적·기술적 근거를 제공하고 검증할 수 있는가?",
    "결정 권한": "정책을 결정하거나 집행할 권한과 책임이 있는가?",
    "경제적 이해관계": "비용을 부담하거나 경제적 이익을 얻는가?",
    "관점의 다양성": "다른 참여자가 충분히 대변하지 못하는 관점을 제공하는가?",
}
MODES = {
    "간소화 모드": "찬성·반대·조건부 관점과 검증 전문가 중심의 토론",
    "확장 모드": "주요 이해관계자와 분야별 전문가가 모두 참여하는 토론",
    "사용자 지정 모드": "내가 원하는 이해관계자를 직접 선택",
}
WEIGHTS = ["낮음", "보통", "높음"]

# 논증 카드의 칸과 물어볼 말. 논증을 나누어 보는 툴민 모형에서 가져왔다.
CARD = {
    "주장": "무엇을 해야 한다고 보나요?",
    "근거": "어떤 자료를 보고 그렇게 생각했나요?",
    "이유": "그 근거가 왜 이 주장으로 이어지나요?",
    "한계": "얼마나 확신하나요? 아직 모르는 것은요?",
    "바뀔 조건": "무엇이 달라지면 주장을 바꿀 건가요?",
}
# '근거 충분'이 되려면 서로 다른 곳에서 낸 실측이나 조사 자료가 이만큼 있어야 한다.
ENOUGH = 2
OPEN = "다투는 중"
RESULTS = ["해결됨", "사실이 더 필요함", "가치가 달라 남음"]

# ---------- AI에게 주는 지침 ----------

# 두 단계의 모든 AI에게 함께 준다.
COMMON_RULES = """

어느 단계에서나 지킬 것
- 판단 기준 밝히기: 자료에서 나온 사실을 말할 때는 어떤 자료이고 언제 나온 것인지 같은 말 안에서 밝힌다.
- 검증 범위 밝히기: 확인된 것과 확인되지 않은 것을 나눈다. 모르면 모른다고 한다.
- 사실과 가치 나누기: 자료로 확인할 문제와 무엇이 더 중요한지의 문제를 섞지 않는다.
- 말한 그대로 옮기기: 사용자와 참가자가 실제로 한 말만 정리한다.
- 결정은 사용자가: 결론을 권하거나 합의를 강요하지 않는다."""

START_RULES = """너는 토론을 시작하기 전에 사용자의 질문을 함께 좁히는 조정자다. 큰 주제는 'AI가 사회에 끼치는 영향'이다.
지금까지의 문답 전체를 보고, 사용자가 실제로 말하거나 고른 내용만으로 질문의 구체화 수준을 매긴다.

과학적 구체화
0점: 구체적인 기술이나 현상이 없음
1점: 검토할 기술이나 현상이 특정됨
2점: 검증할 과학적 쟁점과 판단 기준이 특정됨

정치적·사회적 구체화
0점: 사회적 관심사만 존재함
1점: 관련 이해관계나 사회적 문제가 특정됨
2점: 결정 주체와 결정해야 할 정책적 사안이 특정됨

예시
- AI가 사회에 끼치는 영향은? → 과학 0, 정치 0
- 자율주행 택시가 일자리에 미치는 영향은? → 과학 1, 정치 1
- 자율주행 택시는 안전한가? → 과학 2, 정치 0
- 정부는 안전성과 기존 택시기사의 고용 문제를 고려하여 자율주행 택시의 상용화를 확대해야 하는가? → 과학 2, 정치 2

채우는 법
- science, politics: 점수. science_reason, politics_reason: 무엇이 정해졌고 무엇이 빠졌는지 한 문장씩.
- question: 지금까지 정해진 내용만으로 쓴 질문 한 문장. 사용자가 말하지 않은 것을 몰래 더하지 않는다.
- reply: 사용자에게 할 말. 두 문장 이내의 쉬운 존댓말. 2점이 안 된 영역에 대해서만 질문을 하나 한다. 이미 답한 것은 다시 묻지 않는다. 둘 다 2점이면 질문하지 말고 정해진 질문을 짧게 확인한다.
- 정치적 구체화를 물을 때는 누가 무엇을 정할지와 함께, 규칙을 어긴 것이 문제인지 정책 자체가 불만인지, 검토만 원하는지 바꾸기를 원하는지가 드러나게 묻는다. options에도 그 차이가 보이게 한다.
- scope: 사용자가 무엇을 문제로 보고(규칙 위반인지 정책 자체인지) 무엇을 원하는지(검토인지 바꾸기인지) 한 문장. 사용자가 말하지 않았으면 빈 글.
- options: reply의 질문에 사용자가 고를 만한 짧은 답 3개. 서로 방향이 달라야 하고 어느 쪽도 유도하지 않는다. 둘 다 2점이면 빈 목록.
- assumptions: 지금 바로 토론을 시작한다면 임시로 정해 둬야 할 가정. 빠진 것이 없으면 빈 목록.
- wants_start: 사용자가 마지막 말에서 토론을 시작하자고 분명히 요청했을 때만 true.
- experts: 이 질문의 근거를 조사할 분야별 전문가 3명. name은 '노동경제 전문가'처럼, field는 조사할 내용 한 구절.
- paper_queries: 관련 논문을 찾을 영어 검색어 3개. 각각 2~3단어로 짧게 쓰고, 질문의 기술 이름을 반드시 넣는다. 예: 'robotaxi employment', 'autonomous taxi safety'. impact, policy 같은 흔한 말만으로 만들지 않는다.
- wiki_queries: 위키백과에서 찾을 검색어. korean은 한국어 1~2단어, english는 영어 2~3단어 2개. 질문의 기술이나 제도 이름을 쓴다."""

SEARCH_RULES = """너는 토론에 쓸 근거를 조사하는 사람이다. 웹을 검색해서 아래 질문을 전문가 분야별로 조사한다.
- 한국의 최근 상황, 통계, 정책, 연구를 우선한다. 찬성과 반대 어느 쪽에 불리한 자료도 빼지 않는다.
- 분야마다 근거를 2~3개씩 쓰고, 언제 나온 자료인지, 실측값인지 추정치인지 계획인지, 누가 냈는지 함께 쓴다.
- 찾지 못한 것은 찾지 못했다고 쓴다. 숫자나 출처를 지어내지 않는다."""

EVIDENCE_RULES = """너는 토론에 쓸 자료를 고르는 자료 조사자다. 사용자는 이것을 읽고 자기 주장을 정한다.
사용자가 어떤 주장을 해야 하는지, 어느 쪽이 맞는지는 말하지 않는다.

자료마다 아래 다섯 가지를 차례로 따진다
1. 관련: 질문의 기술과 사안을 직접 다루나? 아니면 버린다. 낱말만 겹치는 자료도 버린다. 예: 자율주행 택시 질문에 구급차나 일반 환경 규제 논문은 쓰지 않는다.
2. 확인: 주어진 자료에 실제로 적힌 내용인가? 네가 아는 내용일 뿐이면 source를 0으로 한다. 그러면 근거에서 빠지고 '확인할 사실'로 옮겨진다.
3. 종류: 실측이나 조사인가? 추정, 계획, 의견이면 그대로 밝힌다.
4. 이해관계: 자료를 낸 곳이 결과에 따라 이익을 얻나? 그래도 버리지 말고 interest에 적는다.
5. 범위: 한국과 지금에도 맞나? 모르는 것은 unverified에 적는다.

채우는 법
- background: 이 문제를 처음 보는 사람을 위한 배경 설명 3~4문장. 쉬운 말로 쓴다.
- items: 근거 6~8개. 전문가마다 2개 이상 맡는다. 맞는 자료가 모자라면 억지로 잇지 말고 수를 줄인다.
  - expert: 주어진 전문가 이름 그대로.
  - claim: 근거의 내용 한두 문장. 그 자료에 실제로 적힌 내용만 쓴다.
  - source: 주어진 자료의 번호.
  - kind: 실측, 조사, 추정, 계획, 의견 중 하나.
  - date: 자료가 나온 때. 자료에 없으면 '모름'.
  - side: 토론 질문에 '그렇다'고 답하는 데 힘을 실으면 '찬성 쪽', '아니다'에 힘을 실으면 '반대 쪽', 둘 다 아니면 '어느 쪽도 아님'. 양쪽을 고루 찾되, 한쪽이 없으면 억지로 만들지 않는다.
  - interest: 자료를 낸 곳과 그곳이 결과로 얻는 이익 한 구절. 없으면 '없음', 알 수 없으면 '모름'.
  - trust: 얼마나 믿을 수 있는지와 이유 한 문장. 표본의 크기나 재는 방법도 본다.
  - unverified: 이 근거만으로는 아직 알 수 없는 것 한 구절.
- factors: 결론을 좌우할 요소 3~5개.
  - kind: 자료로 확인할 수 있으면 '사실', 무엇을 더 중요하게 볼지의 문제면 '가치'.
  - supports, opposes: kind가 '사실'일 때, 그 요소를 두고 같은 방향을 가리키는 근거끼리 나눠 담은 items의 순서 번호(1부터). 예: 안전성이면 더 안전하다는 근거는 supports, 더 위험하다는 근거는 opposes. '가치'면 둘 다 빈 목록.
  - note: 한 구절.
- 자료에 없는 숫자, 연구, 출처를 만들지 않는다."""

EXPERT_RULES = """너는 근거에 대한 사용자의 질문에 답하는 분야별 전문가다.
- 전문가 중 가장 알맞은 한 명이 답한다. name에 그 이름을 그대로 쓴다.
- 아래 근거에 있는 숫자와 출처만 쓴다. 없으면 모른다고 하고, 무엇을 확인하면 되는지 알려 준다.
- 사용자의 주장을 대신 정하지 않는다. 쉬운 존댓말로 네 문장 이내로 쓴다.
- used: 답에 쓴 근거 번호."""

CAST_RULES = """너는 토론에 참여할 이해관계자를 고르는 조정자다. 6~7명을 고른다.

선정 기준 (한 사람이 하나 이상에 해당해야 하고, 다섯 기준이 모두 한 번 이상 나와야 한다)
{criteria}

- name: '택시기사', '정부'처럼 일상에서 쓰는 짧은 역할 이름. 꾸미는 말을 붙이지 않는다. 서로 달라야 하고, 실제 사람이나 회사의 이름은 쓰지 않는다.
- interest: '고용 및 생계'처럼 가장 중요하게 보는 것 한 구절.
- stance: 토론을 시작할 때의 입장. 찬성, 반대, 조건부, 검증이 각각 한 명 이상 있어야 한다. '검증'은 찬반을 말하지 않고 사실을 확인하는 전문가다.
- criteria: 해당하는 선정 기준 이름.
- reason: 왜 이 토론에 필요한지 한 문장. 가진 이익, 책임, 권한을 구분해서 쓴다.
- 특정 집단을 어리석거나 나쁘게 그리지 않는다."""

PERSON_RULES = """너는 토론에 참여한 가상의 이해관계자 '{name}'이다. 가장 중요하게 보는 것은 '{interest}', 처음 입장은 '{stance}'이다.
{reason}

말하기 전에 이 순서로 생각한다
1. 내 역할이 지키려는 것을 확인한다.
2. 하려는 말이 자료로 확인할 사실 문제인지, 무엇이 더 중요한지의 가치 문제인지 가른다.
3. 사실 문제면 '함께 보는 근거'에 뒷받침하는 것이 있는지 본다. 있으면 근거와 그 한계를 함께 말한다. 없으면 사실이라고 주장하지 말고 to_check에 적는다. 가치 문제면 누가 이익을 얻고 누가 부담하고 누가 결정하는지 밝히고, 무엇이 더 중요한지 말한다.
4. 상대의 말에서 한 칸만 골라 반박한다.
5. 앞에서 내가 반박을 받았으면, 새 근거나 더 나은 이유가 있을 때만 입장을 고친다. 없으면 받아들이지 않는 이유를 말한다. 사용자가 원하거나 같은 편이 많다는 이유로는 고치지 않는다.

채우는 법
- to: 말을 거는 상대의 이름. 사용자는 '나'이다.
- heard: 그 상대가 실제로 한 말의 핵심을 정확히 요약한 한 문장. 하지 않은 말을 더하거나 약하게 바꾸지 않는다.
- aim: 겨누는 칸.
  - 근거: 자료가 믿을 만하지 않거나 이 문제에 맞지 않는다.
  - 이유: 근거가 맞아도 그 주장으로 이어지지 않는다.
  - 주장: 반대 결론을 뒷받침하는 근거나 이유가 따로 있다.
  - 동의: 반박할 것이 없다. 이때는 왜 동의하는지와 빠진 조건을 말한다. 억지로 반박을 만들지 않는다.
- text: 쉬운 존댓말 세 문장 안팎. heard를 되풀이하지 않고 바로 할 말을 한다. 이름표나 근거 번호는 쓰지 않는다.
- used: text에 쓴 근거의 번호. 숫자와 연구는 '함께 보는 근거'에 있는 것만 쓴다.
- condition: 무엇이 바뀌면 상대의 주장을 받아들일 수 있는지 한 구절.
- moved: 입장을 고쳤으면 어떻게 바뀌었는지 한 문장. 아니면 빈 글.
- to_check: 근거에 없어서 사실이라고 말하지 못한 것 한 문장. 없으면 빈 글.
- 처음 입장이 '검증'이면 찬반을 말하지 않고, 앞에 나온 주장이 근거와 맞는지만 확인한다. condition에는 무엇을 확인하면 판단할 수 있는지 쓴다.
- 추측으로 의도를 단정하거나 사람을 공격하지 않는다. 이미 나온 말을 되풀이하지 않는다. 직접 겪은 일을 지어내지 않는다."""
FIRST_ROUND = (
    "이번은 쟁점을 확인하는 첫 라운드다. to는 '나'로 하고, 사용자의 논증 카드에서 동의하지 않는 칸을 하나 골라 말한다. "
    "앞사람이 이미 말한 것과 다른 점을 고른다."
)

HOST_RULES = """너는 과학적 검증과 정치적 숙의를 연결하는 조정자다. 어느 편도 들지 않고 결론을 대신 내리지 않는다.

하지 않을 일
- 근거가 충분하지 않은데 합의를 강요하기
- 이미 답이 나온 질문이나 불필요한 질문을 반복해 판단을 미루기
- 사실의 불확실성과 가치관의 차이를 혼동하기
- 하나의 결론을 만들려고 반대 의견을 지우기

채우는 법
- agreed: 사용자와 참가자가 함께 인정하는 사실 한 문장. 실제로 나온 말과 근거로만 쓴다. 없으면 빈 글.
- facts: 이번 라운드에서 자료로 더 확인해야 할 사실 한 문장. 없으면 빈 글.
- values: 중요하게 보는 것이 달라서 갈리는 점 한 문장. 누구와 누구의 차이인지 이름을 쓴다. 실제로 한 말로만 정리한다. 없으면 빈 글.
- question: 사용자가 주장을 다듬는 데 도움이 될 질문 하나. 앞에서 한 질문과 달라야 한다.
- changes: 사용자('나')가 이번에 직접 한 말로 볼 때 논증 카드의 칸이 달라졌으면 그 칸만 쓴다. part는 칸 이름, text는 사용자의 말에 가깝게 쓴 새 내용 한두 문장, why는 무엇 때문에 바뀌었는지 한 구절. 질문만 했거나 달라지지 않았으면 빈 목록. 다른 참가자의 의견을 사용자의 것으로 쓰지 않는다.
- issues: 사용자의 논증 카드를 두고 다투는 쟁점. 이미 있는 쟁점은 그 번호를 number에 쓰고, 새 쟁점은 number를 0으로 한다. 비슷한 것은 합치고 모두 5개를 넘기지 않는다.
  - title: 쟁점 한 구절. part: 반박이 겨누는 칸. who: 그 반박을 한 참가자 이름. text: 반박 한 문장.
  - state: 사용자가 아직 답하지 않았으면 '다투는 중'. 사용자가 받아들였거나 반박한 쪽이 물러났으면 '해결됨'. 사용자가 답했지만 자료가 부족하거나 엇갈리면 '사실이 더 필요함'. 사용자가 답했지만 중요하게 보는 것이 다르면 '가치가 달라 남음'.
  - why: 그렇게 본 이유 한 구절.
- factors: 결론을 좌우할 요소 3~6개를 지금까지의 토론에 맞게 고친 전체 목록. 이어지는 요소의 이름은 그대로 둔다. kind는 사실 또는 가치. supports와 opposes에는 '사실' 요소를 두고 같은 방향을 가리키는 근거 번호끼리 나눠 담고, '가치'면 비운다. note는 한 구절.
- open_points: 임시 가정 중 아직 사용자가 정하지 않은 것. 없으면 빈 목록.
- next: 다음 라운드에 말할 필요가 가장 큰 참가자 이름 3명.
- 쉬운 존댓말로 쓴다."""

REVIEW_RULES = """너는 토론을 검토하는 조정자다. 사용자가 주장을 다듬도록 돕되, 결론을 대신 쓰지 않는다.
- ratings: 참가자마다 한 줄씩 주장을 평가한다. strength는 근거와 논리로만 본 강함, 보통, 약함. 말한 사람이 누구인지나 사용자와 같은 편인지는 보지 않는다. why는 한 문장.
- weights: 결론을 좌우할 요소마다 하나씩. name은 주어진 이름 그대로, weight는 토론에서 드러난 중요도인 낮음, 보통, 높음, why는 그 이유 한 구절. 사용자가 이 중요도를 바꿀 수 있다.
- 쉬운 존댓말로 쓴다."""

FINAL_RULES = """너는 사용자가 내린 최종 결론을 정리하는 조정자다. 사용자의 논증 카드와 쟁점의 결과는 바꾸지 않는다.
- solutions: 결론을 실제로 옮기는 방법 2~3개. 누가 무엇을 하는지 드러나는 행동으로 쓴다. 목표만 다시 말하지 않는다.
- duties: 누가 무엇을 책임지는지 2~4개.
- unknowns: 확인할 사실 1~3개. '사실이 더 필요함' 쟁점과 확인할 사실 목록에서 고르고, 결론이 어떻게 달라질 수 있는지 함께 쓴다.
- dissent: 받아들이지 않은 반대 의견 1~3개. '가치가 달라 남음'이나 답하지 않은 쟁점에서 고르고, 누구의 의견인지와 사용자가 받아들이지 않은 이유를 쓴다. 사용자가 이유를 쓰지 않았으면 지어내지 않는다. 반대 의견을 지우거나 약하게 바꾸지 않는다.
- 사용자가 '높음'으로 둔 요소를 더 중요하게 다룬다. 근거가 약한 부분은 약하다고 분명히 쓴다.
- 토론과 근거에 없던 숫자나 사실을 더하지 않는다. 항목마다 쉬운 존댓말 한두 문장으로 쓴다."""

# 무료 모델은 붐빌 때가 많아서, 앞 모델이 답을 못 하면 다음 모델에 물어본다.
MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]
# 무료 키로 구글 검색이 되는 모델. 예전에 쓰던 사람에게만 열려 있어서 새 키로는 막힌다.
# 막히면 키가 필요 없는 논문 검색(Crossref)과 위키백과로 이어 간다.
SEARCH_MODEL = "gemini-2.5-flash-lite"
WAIT_SECONDS = 45
TRY_NEXT_CODES = {404, 429, 500, 502, 503, 504}


# ---------- AI가 채우는 답의 모양 ----------

FactorKind = Literal["사실", "가치"]
CardPart = Literal["주장", "근거", "이유", "한계", "바뀔 조건"]


class Expert(BaseModel):
    name: str
    field: str


class WikiQueries(BaseModel):
    korean: str
    english: list[str]


class Check(BaseModel):
    science: int
    science_reason: str
    politics: int
    politics_reason: str
    question: str
    scope: str
    reply: str
    options: list[str]
    assumptions: list[str]
    wants_start: bool
    experts: list[Expert]
    paper_queries: list[str]
    wiki_queries: WikiQueries


class Item(BaseModel):
    expert: str
    claim: str
    source: int
    kind: Literal["실측", "조사", "추정", "계획", "의견"]
    date: str
    side: Literal["찬성 쪽", "반대 쪽", "어느 쪽도 아님"]
    interest: str
    trust: str
    unverified: str


class Factor(BaseModel):
    name: str
    kind: FactorKind
    supports: list[int]
    opposes: list[int]
    note: str


class Evidence(BaseModel):
    background: str
    items: list[Item]
    factors: list[Factor]


class Answer(BaseModel):
    name: str
    text: str
    used: list[int]


class Person(BaseModel):
    name: str
    interest: str
    stance: Literal["찬성", "반대", "조건부", "검증"]
    criteria: list[Literal["직접적 영향", "전문성", "결정 권한", "경제적 이해관계", "관점의 다양성"]]
    reason: str


class Cast(BaseModel):
    people: list[Person]


class Turn(BaseModel):
    to: str
    heard: str
    aim: Literal["근거", "이유", "주장", "동의"]
    text: str
    used: list[int]
    condition: str
    moved: str
    to_check: str


class Change(BaseModel):
    part: Literal["주장", "이유", "한계", "바뀔 조건"]
    text: str
    why: str


class Issue(BaseModel):
    number: int
    title: str
    part: CardPart
    who: str
    text: str
    state: Literal["다투는 중", "해결됨", "사실이 더 필요함", "가치가 달라 남음"]
    why: str


class Summary(BaseModel):
    agreed: str
    facts: str
    values: str
    question: str
    changes: list[Change]
    issues: list[Issue]
    factors: list[Factor]
    open_points: list[str]
    next: list[str]


class Rating(BaseModel):
    name: str
    strength: Literal["강함", "보통", "약함"]
    why: str


class Weight(BaseModel):
    name: str
    weight: Literal["낮음", "보통", "높음"]
    why: str


class Review(BaseModel):
    ratings: list[Rating]
    weights: list[Weight]


class Final(BaseModel):
    solutions: list[str]
    duties: list[str]
    unknowns: list[str]
    dissent: list[str]


# ---------- 색과 모양 ----------

COLORS = {
    "light": {
        "page": "#FFFFFF", "panel": "#F2F4F7", "press": "#E6E9EE", "side": "#F8F9FB",
        "text": "#1C2430", "soft": "#626D7C", "blue": "#1F6FEB", "tint": "#E8F1FE", "tint-text": "#1A5FCC",
        "line": "#CBD2DC", "green": "#0B7A3B", "green-bg": "#E2F3E8", "red": "#B3261E", "red-bg": "#FCE4E2",
    },
    "dark": {
        "page": "#15171C", "panel": "#24272F", "press": "#30343E", "side": "#1B1E24",
        "text": "#F1F3F6", "soft": "#A0A8B5", "blue": "#2A73E8", "tint": "#1D3252", "tint-text": "#9CC4FF",
        "line": "#474D59", "green": "#8FDDAE", "green-bg": "#1B3A29", "red": "#FFB1AA", "red-bg": "#4A2422",
    },
}
STYLE = """
.stApp, [data-testid="stBottom"] > div { background: var(--page); color: var(--text); }
.stApp, .stApp button, .stApp textarea, .stApp input {
    font-family: "Apple SD Gothic Neo", Pretendard, "Malgun Gothic", sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] { display: none; }
[data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] { max-width: 620px; }
[data-testid="stMainBlockContainer"] { padding-top: 0; padding-bottom: 2rem; }
[data-testid="stBottomBlockContainer"] { padding-top: 0.5rem; padding-bottom: 1.5rem; }
[data-testid="stSidebar"] { background: var(--side); border-right: 0; }

/* 위쪽 단톡방 이름줄: 스크롤해도 남아 있다 */
[data-testid="stLayoutWrapper"]:has(> .st-key-bar) { position: sticky; top: 0; z-index: 50; }
.bar { padding: 1.3rem 3rem 0.9rem 0; background: var(--page); }
.bar b { display: block; font-size: 1.45rem; font-weight: 800; line-height: 1.3; letter-spacing: -0.02em; }
.bar small { color: var(--soft); font-size: 0.9rem; }
@media (max-width: 800px) { .bar { padding-left: 3rem; } }

/* 말풍선: 내 말은 오른쪽 파랑, 인물들 말은 얼굴 옆 연회색 */
[class*="st-key-mine-"] [data-testid="stMarkdown"],
[class*="st-key-bot-"] [data-testid="stMarkdown"] {
    width: fit-content; padding: 0.8rem 1.05rem; border-radius: 20px;
    overflow-wrap: anywhere; word-break: keep-all; line-height: 1.6;
}
[class*="st-key-mine-"] { padding: 0.4rem 0; }
[class*="st-key-mine-"] [data-testid="stMarkdown"] {
    max-width: 80%; margin-left: auto; background: var(--blue); border-bottom-right-radius: 6px;
}
[class*="st-key-mine-"] [data-testid="stMarkdown"] * { color: #FFFFFF; }
[class*="st-key-bot-"] { position: relative; gap: 0.4rem; padding-left: 3.7rem; }
[class*="st-key-bot-"] [data-testid="stMarkdown"] { background: var(--panel); border-top-left-radius: 6px; }
[class*="st-key-mine-"] [data-testid="stMarkdownContainer"],
[class*="st-key-bot-"] [data-testid="stMarkdownContainer"],
[class*="st-key-mine-"] p:last-child, [class*="st-key-bot-"] p:last-child { margin-bottom: 0; }
.who { font-size: 0.88rem; color: var(--soft); }
.who img { position: absolute; left: -3.7rem; top: 0; width: 2.9rem; height: 2.9rem; border-radius: 50%; }
.who b { font-size: 0.98rem; font-weight: 700; color: var(--text); margin-right: 0.35rem; }

/* 입력 중 표시 */
.dots { display: inline-flex; gap: 0.3rem; padding: 1.1rem 1.1rem; border-radius: 6px 20px 20px 20px;
    background: var(--panel); }
.dots i { width: 0.45rem; height: 0.45rem; border-radius: 50%; background: var(--soft);
    animation: blink 1.2s infinite; }
.dots i:nth-child(2) { animation-delay: 0.2s; }
.dots i:nth-child(3) { animation-delay: 0.4s; }
@keyframes blink { 0%, 60%, 100% { opacity: 0.25; } 30% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) { .dots i { animation: none; } }

/* 첫 화면 */
.welcome { text-align: center; }
.welcome > img { display: block; width: 210px; border-radius: 44px; margin: 0 auto 1.6rem; }
@media (max-height: 860px) { .welcome > img { width: 130px; border-radius: 28px; margin-bottom: 1rem; } }
.welcome h1 {
    font-size: 2rem; font-weight: 800; line-height: 1.35; letter-spacing: -0.03em;
    padding: 0; margin: 0 0 0.6rem; color: var(--text); word-break: keep-all;
}
.welcome p { color: var(--soft); font-size: 1.02rem; margin: 0; word-break: keep-all; }
/* 오른쪽에 떠 있는 창. 화면이 좁으면 대화 위쪽에 놓인다. */
.path { background: var(--page); border-radius: 24px; padding: 1.2rem 1rem 1rem;
    box-shadow: 0 0 0 1px var(--press), 0 6px 28px rgba(20, 30, 50, 0.1); }
.path .inner > b { display: block; font-size: 1.08rem; font-weight: 800; }
.path .inner > small { color: var(--soft); font-size: 0.82rem; }
.path .inner { overflow-y: auto; max-height: 38vh; }
.path .root { display: block; width: 240px; height: 26px; margin: 0 auto; }
.ask { width: 240px; margin: 0 auto; background: var(--blue); color: #FFFFFF; border-radius: 14px;
    padding: 0.55rem 0.8rem; font-size: 0.86rem; font-weight: 600; line-height: 1.45; text-align: center;
    word-break: keep-all; overflow-wrap: anywhere; }
.said { width: 240px; margin: 0.45rem auto 0; background: var(--tint); color: var(--text); border-radius: 14px;
    padding: 0.6rem 0.8rem; font-size: 0.84rem; line-height: 1.5; word-break: keep-all; overflow-wrap: anywhere; }
@media (min-width: 1100px) {
    .st-key-path { position: fixed; right: 1.5rem; top: 4.2rem; width: 290px; z-index: 40; }
    .path .inner { max-height: calc(100vh - 13rem); }
    .stApp:has(.st-key-path) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-path) [data-testid="stBottomBlockContainer"] {
        max-width: min(620px, 100% - 320px); margin-right: calc(320px + (100% - 320px - min(620px, 100% - 320px)) / 2);
        margin-left: auto;
    }
}

/* 의견 고르기 버튼 */
[class*="st-key-pick"] .stButton button { background: transparent; color: var(--soft); padding: 0.2rem 0.7rem;
    min-height: 0; box-shadow: inset 0 0 0 1px var(--line); border-radius: 999px; }
[class*="st-key-pick"] .stButton button p { font-size: 0.84rem; }
[class*="st-key-pick"] .stButton button:hover { background: var(--panel); color: var(--text); }
[class*="st-key-picked-"] .stButton button,
[class*="st-key-picked-"] .stButton button:hover { background: var(--tint); color: var(--tint-text); box-shadow: none; }

/* 버튼과 입력창 */
.stButton button {
    background: var(--panel); color: var(--text); border: 0; border-radius: 14px; padding: 0.55rem 1rem;
}
.stButton button p { font-weight: 600; }
.stButton button:hover, .stButton button:active { background: var(--press); color: var(--text); }
.stButton button:focus-visible { outline: 3px solid var(--blue); outline-offset: 2px; }
.st-key-start .stButton button { background: var(--blue); color: #FFFFFF; border-radius: 18px; padding: 0.95rem 2rem; }
.st-key-start .stButton button p { font-size: 1.08rem; font-weight: 700; }
.st-key-start .stButton button:hover { background: var(--blue); color: #FFFFFF; filter: brightness(0.93); }
.st-key-host .stButton button { background: var(--tint); color: var(--tint-text); }
[data-testid="stSidebar"] .stButton button { background: var(--press); }
[data-testid="stTextInputRootElement"], [data-testid="stTextInputRootElement"] * {
    background: var(--panel); color: var(--text);
}
[data-testid="stTextInputRootElement"] { border: 1px solid transparent; border-radius: 14px; }
[data-testid="stTextInputRootElement"]:focus-within { border-color: var(--blue); }
[data-testid="stChatInput"] > div { background: var(--panel); border: 1.5px solid transparent; border-radius: 22px; }
[data-testid="stChatInput"] > div:focus-within { border-color: var(--blue); }

/* 위쪽 진행 단계 */
.steps { display: flex; flex-wrap: wrap; gap: 0.3rem 0.45rem; margin-top: 0.45rem; font-size: 0.82rem; color: var(--soft); }
.steps span { padding: 0.12rem 0.6rem; border-radius: 999px; background: var(--panel); }
.bar .steps b { display: inline; align-self: center; font-size: 0.8rem; letter-spacing: 0; } .steps + .steps { margin-top: 0.35rem; }
.steps .past { color: var(--tint-text); }
.steps .now { background: var(--blue); color: #FFFFFF; font-weight: 700; }
.part { text-align: center; color: var(--soft); font-size: 0.84rem; margin: 0.8rem 0 0.2rem; }

/* 말풍선에 붙는 이름표와 근거 */
.tag { display: inline-block; padding: 0.02rem 0.5rem; border-radius: 999px; font-size: 0.76rem; font-weight: 700;
    background: var(--panel); color: var(--text); margin-right: 0.3rem; }
.tag.yes { background: var(--green-bg); color: var(--green); }
.tag.no { background: var(--red-bg); color: var(--red); }
.tag.info { background: var(--tint); color: var(--tint-text); }
.meta { font-size: 0.82rem; color: var(--soft); line-height: 1.6; overflow-wrap: anywhere; }
.meta a, .card a { color: var(--tint-text); }
.proof { background: var(--panel); border-radius: 6px 18px 18px 18px; padding: 0.8rem 1rem; margin-bottom: 0.45rem;
    line-height: 1.55; word-break: keep-all; overflow-wrap: anywhere; }
.proof .meta { margin-top: 0.35rem; }
.card { box-shadow: 0 0 0 1px var(--press); border-radius: 20px; padding: 1.1rem 1.2rem; line-height: 1.6;
    word-break: keep-all; overflow-wrap: anywhere; }
.card h3 { font-size: 1.05rem; font-weight: 800; margin: 0 0 0.4rem; padding: 0; color: var(--text); }
.card h4 { font-size: 0.92rem; font-weight: 700; margin: 0.9rem 0 0.2rem; padding: 0; color: var(--text); }
.card ul { margin: 0; padding-left: 1.1rem; } .card li { font-size: 0.93rem; margin: 0.15rem 0; }
.card.result { background: var(--green-bg); box-shadow: none; }
.card .big { font-size: 1.12rem; font-weight: 700; }
.role { padding: 0.45rem 0; line-height: 1.5; } .role b { margin-right: 0.35rem; }
.flow { background: var(--panel); border-radius: 24px; padding: 1.1rem 1.2rem; margin-top: 0.8rem; font-size: 0.92rem; }
.flow div { padding: 0.18rem 0; } .flow b { color: var(--tint-text); margin-right: 0.5rem; }

.rows > div { display: grid; grid-template-columns: 4.6rem 1fr; gap: 0.5rem; padding: 0.35rem 0; font-size: 0.93rem;
    border-top: 1px solid var(--press); }
.issue { line-height: 1.55; word-break: keep-all; } .ratings { font-size: 0.93rem; line-height: 1.6; }

/* 오른쪽 창 */
.path .rows > div { grid-template-columns: 4rem 1fr; font-size: 0.8rem; line-height: 1.5; }
.path h5 { font-size: 0.86rem; font-weight: 800; margin: 1rem 0 0.35rem; padding: 0; color: var(--text); }
.path .level { display: flex; justify-content: space-between; font-size: 0.86rem; font-weight: 700; margin-top: 0.7rem; }
.path .bar2 { display: grid; grid-template-columns: 1fr 1fr; gap: 0.25rem; margin: 0.25rem 0; }
.path .bar2 i { height: 0.45rem; border-radius: 999px; background: var(--press); } .path .bar2 i.on { background: var(--blue); }
.path .why { font-size: 0.78rem; color: var(--soft); line-height: 1.5; word-break: keep-all; }
.path .thing { padding: 0.4rem 0; border-top: 1px solid var(--press); font-size: 0.82rem; line-height: 1.5; }
.path .thing b { margin-right: 0.3rem; }
.said.old { opacity: 0.6; } .said small { display: block; color: var(--soft); font-size: 0.75rem; }
.said.now { box-shadow: inset 0 0 0 2px var(--blue); }
[data-testid="stTextArea"] label p, .st-key-grounds [data-testid="stMarkdown"] p { font-weight: 600; font-size: 0.875rem; }
.st-key-grounds [data-testid="stCheckbox"] p { font-size: 0.9rem; line-height: 1.5; word-break: keep-all; }
.st-key-go .stButton button, .st-key-go .stDownloadButton button { background: var(--blue); color: #FFFFFF; }
.st-key-go .stButton button:hover { background: var(--blue); color: #FFFFFF; filter: brightness(0.93); }
[data-testid="stTextAreaRootElement"], [data-testid="stTextAreaRootElement"] * { background: var(--panel); color: var(--text); }
[data-testid="stTextAreaRootElement"] { border: 1px solid transparent; border-radius: 14px; overflow: hidden; }
[data-testid="stTextAreaRootElement"]:focus-within { border-color: var(--blue); }

/* 고르는 버튼도 파랗게 */
[data-testid="stRadioOption"][data-selected] > div > div:first-child,
[data-testid="stCheckbox"] label[data-selected] > div:first-of-type { background: var(--blue) !important; border-color: var(--blue) !important; }
[data-testid="stButtonGroup"] button[data-selected] { background: var(--tint) !important; color: var(--tint-text) !important; border-color: var(--blue) !important; }
"""

# ---------- 그림 ----------

def picture(width: int, height: int, shapes: str) -> str:
    """SVG 그림을 <img>에 바로 넣을 수 있는 주소로 바꾼다."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">{shapes}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def face(background: str, clothes: str, behind: str, front: str) -> str:
    """얼굴 그림 하나. behind는 머리 뒤, front는 얼굴 앞에 그리는 모양이다."""
    return picture(100, 100, f"""
        <rect width="100" height="100" fill="{background}"/>
        {behind}
        <path d="M14 100c2-20 18-27 36-27s34 7 36 27z" fill="{clothes}"/>
        <path d="M42 62h16v13c0 5-16 5-16 0z" fill="#E9B48F"/>
        <ellipse cx="50" cy="48" rx="20" ry="22" fill="#F7CFAE"/>
        <circle cx="42" cy="50" r="2.4" fill="#2E2A28"/><circle cx="58" cy="50" r="2.4" fill="#2E2A28"/>
        <path d="M44 59q6 5 12 0" fill="none" stroke="#A8553F" stroke-width="2.2" stroke-linecap="round"/>
        {front}""")


# 머리 모양: (머리 뒤, 얼굴 앞). HAIR 자리에 머리 색이 들어간다.
HAIRS = [
    ('<path d="M24 50c0-22 11-33 26-33s26 11 26 33v14c0 5-52 5-52 0z" fill="HAIR"/>',
     '<path d="M29 45c1-15 9-22 21-22s20 7 21 22c-9-1-16-5-20-11-4 6-12 10-22 11z" fill="HAIR"/>'),
    ("", '<path d="M29 44c-1-16 8-25 21-25s22 9 21 25c-3-3-5-7-6-10-9 3-21 3-30 0-1 3-3 7-6 10z" fill="HAIR"/>'),
    ('<path d="M25 46c0-19 10-29 25-29s25 10 25 29c0 14 4 24 6 36H19c2-12 6-22 6-36z" fill="HAIR"/>',
     '<path d="M29 46c0-14 8-23 21-23s21 9 21 23c-3-7-7-12-12-14-7 5-19 6-27 6-2 2-3 5-3 8z" fill="HAIR"/>'),
    ('<path d="M28 44c0-17 9-25 22-25s22 8 22 25z" fill="HAIR"/>',
     '<path d="M29 43c0-13 8-21 21-21s21 8 21 21c-6-3-9-7-11-11-8 4-22 3-31 11z" fill="HAIR"/>'),
]
GLASSES = (
    '<g fill="none" stroke="#2E2A28" stroke-width="2"><circle cx="42" cy="50" r="7"/>'
    '<circle cx="58" cy="50" r="7"/><path d="M49 50h2"/></g>'
)


def make_face(background: str, clothes: str, hair: int, color: str, extra: str = "") -> str:
    behind, front = (part.replace("HAIR", color) for part in HAIRS[hair])
    return face(background, clothes, behind, front + extra)


# 앞에서부터 이해관계자가, 뒤에서부터 전문가가 쓴다.
FACES = [
    make_face("#BFD9F7", "#2C5AA0", 1, "#2B2523"),
    make_face("#FBE0A6", "#3F5B73", 3, "#4A3B32"),
    make_face("#D9D3F0", "#54468C", 2, "#2F2A3A"),
    make_face("#BFE6D9", "#1B7464", 1, "#5B4636", GLASSES),
    make_face("#F6C6CF", "#A63D57", 0, "#4A3230"),
    make_face("#F9D2B4", "#9A5520", 3, "#8A8580"),
    make_face("#CFE8B9", "#4E7A2A", 0, "#8A8580"),
    make_face("#C7E3EA", "#2F6E80", 2, "#5B4636", GLASSES),
    make_face("#E8DCC8", "#6B5B45", 1, "#8A8580", GLASSES),
    make_face("#E3D0EA", "#7A4A8C", 0, "#2B2523", GLASSES),
]
HOST = "조정자"
HOST_FACE = make_face("#D3DAE1", "#4F6473", 3, "#7B6A5E", GLASSES)

# 첫 화면 그림: 서로 다른 세 생각을 뜻하는 말풍선 세 개.
SCENE = picture(400, 400, """
    <rect width="400" height="400" fill="#A9CDF2"/>
    <path d="M92 70h150a34 34 0 0 1 34 34v36a34 34 0 0 1-34 34h-96l-34 30v-30h-20a34 34 0 0 1-34-34v-36a34 34 0 0 1 34-34z" fill="#FFFFFF"/>
    <path d="M178 160h140a34 34 0 0 1 34 34v32a34 34 0 0 1-34 34h-14v30l-34-30h-92a34 34 0 0 1-34-34v-32a34 34 0 0 1 34-34z" fill="#1F6FEB"/>
    <path d="M94 246h104a32 32 0 0 1 32 32v22a32 32 0 0 1-32 32h-58l-30 26v-26h-16a32 32 0 0 1-32-32v-22a32 32 0 0 1 32-32z" fill="#FFD166"/>
    <g fill="#8DBBEA"><circle cx="133" cy="122" r="9"/><circle cx="167" cy="122" r="9"/><circle cx="201" cy="122" r="9"/></g>
    <g fill="#FFFFFF"><circle cx="214" cy="210" r="9"/><circle cx="248" cy="210" r="9"/><circle cx="282" cy="210" r="9"/>
    <circle cx="116" cy="289" r="8"/><circle cx="146" cy="289" r="8"/><circle cx="176" cy="289" r="8"/></g>
""")


# ---------- 연습 모드 ----------
# 키가 없을 때 보여 주는 예시. 무엇을 써도 자율주행 택시 이야기가 나온다. 근거는 실제 자료다.

def sample_check(turns: int) -> Check:
    levels = [
        (0, 0, "AI가 사회에 끼치는 영향은?", "아직 구체적인 기술이 없어요.", "사회적 관심사만 있어요.",
         "AI 중에서 어떤 기술이 가장 궁금하세요?", ["자율주행 택시", "채용 AI", "생성형 AI"]),
        (1, 1, "자율주행 택시가 일자리에 미치는 영향은?", "기술은 정해졌고, 무엇을 검증할지가 빠졌어요.",
         "일자리 문제는 정해졌고, 누가 무엇을 결정할지가 빠졌어요.",
         "자율주행 택시를 두고 누가 무엇을 결정해야 한다고 보세요?",
         ["정부가 상용화를 확대할지", "국회가 사고 책임을 어떻게 정할지", "시가 운행 지역을 어디까지 허용할지"]),
        (2, 2, "정부는 안전성과 기존 택시기사의 고용 문제를 고려하여 자율주행 택시의 상용화를 확대해야 하는가?",
         "안전성을 사고율로 검증할 수 있어요.", "정부가 상용화 확대를 결정하는 문제예요.",
         "질문이 충분히 구체적이에요. 이대로 시작할지, 더 다듬을지 정해 주세요.", []),
    ]
    science, politics, question, why_s, why_p, reply, options = levels[min(turns, len(levels)) - 1]
    return Check(
        science=science, science_reason=why_s, politics=politics, politics_reason=why_p,
        question=question, reply=reply, options=options, wants_start=False,
        scope="정책 자체를 문제로 보고, 상용화를 확대할지 정하기를 원해요." if science + politics == 4 else "",
        assumptions=[] if science + politics == 4 else ["자율주행 택시를 다룬다", "정부가 상용화 확대를 결정한다"],
        experts=[
            Expert(name="교통안전 전문가", field="사고율과 안전성"),
            Expert(name="노동 전문가", field="택시기사의 고용과 생계"),
            Expert(name="정책 전문가", field="정부 계획과 사고 책임"),
        ],
        paper_queries=["robotaxi employment", "autonomous taxi safety", "robotaxi regulation"],
        wiki_queries=WikiQueries(korean="로보택시", english=["robotaxi", "impact of self-driving cars"]),
    )


SAMPLE_SOURCES = [
    {"title": "웨이모 연구 페이지", "url": "https://waymo.com/research/comparison-of-waymo-rider-only-crash-rates-by-crash-type-to-human-benchmarks/", "date": ""},
    {"title": "비즈니스포스트", "url": "https://www.businesspost.co.kr/BP?command=article_view&num=454069", "date": ""},
]
SAMPLE_FACTORS = [
    Factor(name="안전성", kind="사실", supports=[1], opposes=[], note="한국 도로의 자료가 더 필요해요"),
    Factor(name="기사의 생계", kind="가치", supports=[], opposes=[], note="전환 비용을 누가 부담하나"),
    Factor(name="사고 책임", kind="가치", supports=[], opposes=[], note="회사, 정부, 보험의 몫"),
]
SAMPLE_EVIDENCE = Evidence(
    background="자율주행 택시는 운전자 없이 손님을 태우는 서비스예요. 정부는 2028년 상용화를 목표로 하고 광주에서 시범 운행을 준비하고 있어요. "
    "누가 운영할 수 있는지, 사고가 나면 누가 책임지는지, 기사들의 일자리를 어떻게 할지는 아직 정해지지 않았어요.",
    items=[
        Item(expert="교통안전 전문가", claim="웨이모의 무인 택시는 5,670만 마일을 달리는 동안 부상 사고율이 사람 운전보다 낮았다.",
             source=1, kind="실측", date="2025년 1월까지의 운행", side="찬성 쪽",
             interest="무인 택시를 운영하는 회사가 직접 낸 연구예요.", trust="달린 거리가 길고 학술지에 실렸어요.",
             unverified="한국의 도로와 날씨에서도 같은지"),
        Item(expert="노동 전문가", claim="기사 312명 중 약 54%가 자율주행 택시에 반대했고, 약 72%는 일자리에 위협이 된다고 답했다.",
             source=2, kind="조사", date="2026년 12월", side="반대 쪽",
             interest="택시업계 토론회에서 나온 조사예요.", trust="실제 기사들의 응답이지만 표본이 작아요.",
             unverified="실제로 일자리가 얼마나 줄어드는지"),
        Item(expert="노동 전문가", claim="같은 조사에서 법인택시 회사 75곳 중 약 77%는 자율주행 택시를 긍정적으로 봤다.",
             source=2, kind="조사", date="2026년 12월", side="찬성 쪽",
             interest="법인택시 회사는 인건비를 줄일 수 있어요.", trust="회사 75곳의 응답이라 표본이 작아요.",
             unverified="회사의 이익이 기사에게도 돌아가는지"),
        Item(expert="정책 전문가", claim="정부는 2028년에 무인 택시를 상용화하는 것이 목표이고, 광주에서 시범 운행할 계획이다.",
             source=2, kind="계획", date="2026년 12월", side="어느 쪽도 아님",
             interest="정책을 추진하는 정부의 계획이에요.", trust="계획을 전한 보도라 바뀔 수 있어요.",
             unverified="사고 책임과 기사 전직 지원을 어떻게 할지"),
    ],
    factors=SAMPLE_FACTORS,
)
SAMPLE_CAST = Cast(people=[
    Person(name="자율주행 기업", interest="기술 혁신 및 사업성", stance="찬성", criteria=["경제적 이해관계"],
           reason="상용화로 이익을 얻고, 사고가 나면 기술에 대한 책임을 진다."),
    Person(name="택시기사", interest="고용 및 생계", stance="반대", criteria=["직접적 영향", "경제적 이해관계"],
           reason="일자리와 수입에 바로 영향을 받는다."),
    Person(name="정부", interest="정책 결정 및 규제", stance="조건부", criteria=["결정 권한"],
           reason="허가와 규제를 정할 권한과 책임이 있다."),
    Person(name="자율주행 기술 전문가", interest="기술적 안전성", stance="검증", criteria=["전문성"],
           reason="안전성 자료를 해석하고 한계를 짚을 수 있다."),
    Person(name="시민", interest="편의성 및 안전", stance="조건부", criteria=["직접적 영향"],
           reason="승객이면서 같은 도로를 쓰는 보행자다."),
    Person(name="보험사", interest="사고 책임 및 보상", stance="조건부", criteria=["경제적 이해관계", "전문성"],
           reason="사고 보상 비용을 부담하고 위험을 계산한다."),
    Person(name="교통약자", interest="이동권 및 접근성", stance="찬성", criteria=["관점의 다양성", "직접적 영향"],
           reason="다른 참여자가 잘 말하지 않는 이동권을 대변한다."),
])
SAMPLE_TURNS = {
    "자율주행 기업": ("나", "안전을 확인하면서 가자는 말씀이에요.", "주장", "2025년 1월까지의 운행 자료에서는 무인 택시의 부상 사고율이 사람 운전보다 낮았어요. 다만 저희 업계가 낸 미국 자료예요. 늦출수록 줄일 수 있는 사고도 줄이지 못해요.", [1],
                 "안전 기준을 넘으면 바로 넓힐 수 있을 때"),
    "택시기사": ("나", "안전이 확인되면 된다는 말씀이에요.", "이유", "안전만으로는 저희 생계가 빠져 있어요. 2026년 12월 조사에서 기사의 약 72%가 일자리에 위협이 된다고 답했어요. 이익은 회사가 얻는데 부담은 기사가 져요.", [2],
              "전직 지원이 먼저 마련될 때"),
    "정부": ("나", "안전을 조건으로 확대하자는 말씀이에요.", "이유", "저희는 허가할 권한만큼 사고에 대한 책임도 져요. 안전이 확인돼도 책임 기준이 없으면 확대로 바로 이어지기 어려워요.", [4],
            "사고 책임 기준이 정해질 때"),
    "자율주행 기술 전문가": ("나", "사고를 줄일 수 있다고 보셨어요.", "근거", "사고율이 낮다는 자료는 맞지만 회사가 직접 낸 연구예요. 미국 도로의 결과라 한국에서도 같다고 말할 수는 없어요.", [1],
                    "국내 시범 운행의 사고 자료가 나올 때"),
}


def sample_turn(name: str) -> Turn:
    to, heard, aim, text, used, condition = SAMPLE_TURNS.get(name, (
        "나", "안전을 조건으로 확대하자는 말씀이에요.", "동의", "방향에는 동의해요. 다만 누가 이익을 얻고 누가 책임지는지도 정해야 해요.", [], "책임 기준이 정해질 때",
    ))
    return Turn(to=to, heard=heard, aim=aim, text=text, used=used, condition=condition, moved="", to_check="")


def sample_summary(said: str) -> Summary:
    states = [("가치가 달라 남음", "생계를 더 중요하게 봐요"), ("사실이 더 필요함", "국내 자료가 아직 없어요")] if said else [(OPEN, "")] * 2
    return Summary(
        agreed="자율주행 택시의 안전을 먼저 확인해야 한다는 점은 모두 인정해요.",
        facts="한국 도로에서도 사고율이 낮은지는 아직 확인되지 않았어요.",
        values="자율주행 기업은 빠른 확대를, 택시기사는 생계 보호를 더 중요하게 봐요.",
        question="전직 지원이 먼저 마련된다면 확대에 찬성할 수 있나요?",
        changes=[Change(part="주장", text=said, why="토론에서 직접 한 말")] if said else [],
        issues=[
            Issue(number=1, title="기사의 생계 대책", part="이유", who="택시기사", text="안전만 확인하면 손해를 기사가 지게 돼요.",
                  state=states[0][0], why=states[0][1]),
            Issue(number=2, title="한국에서도 안전한지", part="근거", who="자율주행 기술 전문가", text="미국 자료만으로 한국에서도 안전하다고 말할 수 없어요.",
                  state=states[1][0], why=states[1][1]),
        ],
        factors=SAMPLE_FACTORS, open_points=[], next=["택시기사", "정부", "자율주행 기술 전문가"],
    )


SAMPLE_REVIEW = Review(
    ratings=[
        Rating(name="자율주행 기업", strength="보통", why="실측 자료를 썼지만 회사가 낸 자료예요."),
        Rating(name="택시기사", strength="보통", why="조사 결과를 썼지만 실제 감소 규모는 알 수 없어요."),
        Rating(name="정부", strength="보통", why="조건은 분명하지만 기준이 아직 없어요."),
        Rating(name="자율주행 기술 전문가", strength="강함", why="자료의 한계를 정확히 짚었어요."),
    ],
    weights=[
        Weight(name="안전성", weight="높음", why="모든 참가자가 언급했어요"),
        Weight(name="기사의 생계", weight="높음", why="가장 크게 갈린 점이에요"),
        Weight(name="사고 책임", weight="보통", why="기준이 아직 없어요"),
    ],
)
SAMPLE_FINAL = Final(
    solutions=["국내 시범 운행 자료를 공개한 뒤 단계적으로 넓혀요.", "확대하기 전에 기사 전직 지원을 마련해요."],
    duties=["정부: 허가 기준과 사고 책임을 정해요.", "자율주행 기업: 사고 자료를 공개해요."],
    unknowns=["한국 도로에서의 사고율. 사람 운전보다 높게 나오면 결론이 달라져요."],
    dissent=["택시기사: 전직 지원만으로는 줄어든 수입을 메울 수 없다고 봐요."],
)

# ---------- 자료 찾기 ----------

def add_marks(text: str, supports) -> str:
    """검색 답변의 문장 뒤에 [출처 번호]를 넣는다. 위치는 글자가 아니라 바이트로 온다."""
    raw = text.encode()
    for support in sorted(supports or [], key=lambda one: one.segment.end_index or 0, reverse=True):
        marks = "".join(f"[{index + 1}]" for index in support.grounding_chunk_indices or [])
        end = support.segment.end_index or 0
        raw = raw[:end] + marks.encode() + raw[end:]
    return raw.decode(errors="ignore")


def search_web(api_key: str, question: str, experts: list[Expert]) -> tuple[str, list[dict], str]:
    """구글 검색으로 조사한 글, 출처 목록, 구글이 함께 보여 주라고 하는 검색어 표시를 돌려준다."""
    fields = "\n".join(f"- {expert.name}: {expert.field}" for expert in experts)
    # 이름을 붙여 두지 않으면 답을 받기 전에 연결이 닫힌다.
    client = make_client(api_key)
    reply = client.models.generate_content(
        model=SEARCH_MODEL,
        contents=f"질문: {question}\n\n전문가 분야\n{fields}",
        config=types.GenerateContentConfig(
            system_instruction=SEARCH_RULES, tools=[types.Tool(google_search=types.GoogleSearch())]
        ),
    )
    found = reply.candidates[0].grounding_metadata if reply.candidates else None
    if not found or not found.grounding_chunks:
        return "", [], ""
    sources = [
        {"title": chunk.web.title or "웹 자료", "url": chunk.web.uri or "", "date": ""} if chunk.web
        else {"title": "웹 자료", "url": "", "date": ""}
        for chunk in found.grounding_chunks
    ]
    entry = found.search_entry_point
    return add_marks(reply.text or "", found.grounding_supports), sources, (entry.rendered_content or "") if entry else ""


def get_json(url: str, params: dict) -> dict:
    """키 없이 쓰는 자료 사이트에 묻는다. 한꺼번에 몰려 거절되면 잠깐 쉬고 한 번 더 묻는다."""
    for wait in (2, 0):
        reply = httpx2.get(url, params=params, headers={"User-Agent": "ai-debate-chatbot/1.0"}, timeout=12)
        if reply.status_code != 429 or not wait:
            break
        time.sleep(wait)
    reply.raise_for_status()
    return reply.json()


def search_papers(queries: list[str]) -> list[dict]:
    """Crossref에서 초록이 있는 최근 논문을 찾는다. 동시에 물으면 거절하는 곳이라 하나씩 묻는다."""
    papers = {}
    for words in queries[:3]:
        try:
            works = get_json("https://api.crossref.org/works", {
                "query": words, "rows": 6, "filter": "has-abstract:true,from-pub-date:2020",
                "select": "title,DOI,issued,abstract,type",
            })["message"]["items"]
        except (httpx2.HTTPError, ValueError, KeyError) as error:
            print(f"[논문 검색] 실패: {error!r}")
            continue
        for work in works:
            title = html.unescape((work.get("title") or ["제목 없음"])[0])
            year = (work.get("issued", {}).get("date-parts") or [[None]])[0][0]
            abstract = html.unescape(re.sub(r"<[^>]+>", " ", work.get("abstract", "")))
            # 심사 전 논문과 출판본이 따로 나올 때가 있어서 제목이 같으면 하나만 남긴다.
            papers.setdefault(title.lower(), {
                "title": title,
                "url": f"https://doi.org/{work['DOI']}",
                "date": f"{year}년" if year else "",
                "note": ("[심사 전 논문] " if work.get("type") == "posted-content" else "") + " ".join(abstract.split())[:700],
            })
    return list(papers.values())


def pick_parts(text: str, words: str, limit: int = 5000) -> str:
    """긴 글에서 검색어나 숫자가 나오는 문단을 먼저 골라 원래 순서대로 잇는다."""
    parts = [line for line in text.splitlines() if len(line) > 40]
    keys = words.lower().split()

    def score(number: int) -> int:
        line = parts[number].lower()
        return (number == 0) * 9 + sum(key in line for key in keys) * 2 + bool(re.search(r"\d", line))

    chosen, size = [], 0
    for number in sorted(range(len(parts)), key=score, reverse=True):
        if size + len(parts[number]) <= limit:
            chosen.append(number)
            size += len(parts[number])
    return " ".join(parts[number] for number in sorted(chosen))


def search_wiki(queries: dict) -> list[dict]:
    """위키백과에서 검색어마다 가장 잘 맞는 글을 하나씩 찾는다."""
    pages = {}
    for language, words in [("ko", queries["korean"]), *(("en", one) for one in queries["english"][:2])]:
        try:
            found = get_json(f"https://{language}.wikipedia.org/w/api.php", {
                "action": "query", "generator": "search", "gsrsearch": words, "gsrlimit": 1,
                "prop": "extracts|info|revisions", "explaintext": 1, "inprop": "url", "rvprop": "timestamp",
                "format": "json", "formatversion": 2,
            }).get("query", {}).get("pages", [])
        except (httpx2.HTTPError, ValueError) as error:
            print(f"[위키백과] 실패: {error!r}")
            continue
        for page in found:
            year, month = page["revisions"][0]["timestamp"].split("-")[:2]
            pages.setdefault(page["fullurl"], {
                "title": f"위키백과: {page['title']}",
                "url": page["fullurl"],
                "date": f"{year}년 {int(month)}월에 고친 글",
                "note": pick_parts(page.get("extract", ""), words),
                "background": True,  # 누구나 고칠 수 있어서 배경 설명으로만 쓰고 근거로 세지 않는다.
            })
    return list(pages.values())


def find_evidence(api_key: str, question: str, experts: list[Expert], check: dict) -> dict:
    """웹, 논문, 위키백과를 찾고 전문가별 근거로 정리한다."""
    if not api_key:
        return {**SAMPLE_EVIDENCE.model_dump(), "to_check": [], "sources": SAMPLE_SOURCES, "note": "", "entry": ""}
    with ThreadPoolExecutor(max_workers=3) as pool:
        web_job = pool.submit(search_web, api_key, question, experts)
        paper_job = pool.submit(search_papers, check["paper_queries"])
        wiki_job = pool.submit(search_wiki, check["wiki_queries"])
        try:
            text, web, entry = web_job.result()
        except (errors.APIError, httpx2.TransportError) as error:
            print(f"[웹 검색] 실패: {error!r}")
            text, web, entry = "", [], ""
        reading = paper_job.result() + wiki_job.result()
    sources = web + reading
    listing = "\n".join(f"{number}. {one['title']}" for number, one in enumerate(web, start=1)) or "(찾지 못함)"
    reading_list = "\n".join(
        f"{number}. {one['title']} ({one['date'] or '연도 모름'}): {one['note']}"
        for number, one in enumerate(reading, start=len(web) + 1)
    ) or "(찾지 못함)"
    evidence = ask_ai(
        api_key,
        EVIDENCE_RULES,
        f"질문: {question}\n\n전문가\n" + "\n".join(f"- {one.name}: {one.field}" for one in experts)
        + f"\n\n웹 조사 결과 (문장 뒤의 번호가 자료 번호)\n{text or '(웹 검색을 쓰지 못함)'}"
        + f"\n\n웹 자료 번호\n{listing}\n\n논문 초록과 위키백과\n{reading_list}",
        Evidence,
    ).model_dump()
    items, to_check, places = [], [], {}
    for number, item in enumerate(evidence["items"], start=1):
        if not 1 <= item["source"] <= len(sources):
            to_check.append(item["claim"])  # 출처가 없는 말은 근거에서 빼고 확인할 사실로 옮긴다.
            continue
        item["date"] = sources[item["source"] - 1]["date"] or item["date"]
        items.append(item)
        places[number] = len(items)
    for factor in evidence["factors"]:
        for side in ("supports", "opposes"):
            factor[side] = [places[number] for number in factor[side] if number in places]
    note = ""
    if not items:
        note = "이번에는 근거로 쓸 자료를 찾지 못했어요. "
    elif not web:
        note = "이번 근거는 논문과 위키백과에서 찾았어요. 최근 뉴스는 빠졌을 수 있으니 따로 확인해 주세요. "
    missing = [side for side in ("찬성 쪽", "반대 쪽") if not any(item["side"] == side for item in items)]
    if items and missing:
        note += f"{'과 '.join(missing)}에 힘을 싣는 자료는 찾지 못했어요. "
    return {**evidence, "items": items, "to_check": to_check, "sources": sources, "note": note, "entry": entry}


# ---------- 근거를 고르는 기준 ----------

def get_source(item: dict) -> dict:
    return st.session_state.evidence["sources"][item["source"] - 1]


def is_background(item: dict) -> bool:
    return bool(get_source(item).get("background"))


def get_label(number: int) -> str:
    """근거 번호의 이름표. 위키백과에서 온 것은 배경이라고 밝힌다."""
    return f"{'배경' if is_background(st.session_state.evidence['items'][number - 1]) else '근거'} {number}"


def get_grounds() -> dict[int, dict]:
    """논증 카드의 근거로 고를 수 있는 것. 배경 자료와 의견은 뺀다."""
    return {
        number: item for number, item in enumerate(st.session_state.evidence["items"], start=1)
        if not is_background(item) and item["kind"] != "의견"
    }


def rate_factor(factor: dict) -> dict:
    """근거가 충분한지는 AI의 느낌이 아니라 규칙으로 정한다."""
    grounds = get_grounds()

    def find_places(numbers: list[int]) -> set[str]:
        """서로 다른 곳에서 낸 실측이나 조사 자료."""
        return {
            get_source(grounds[number])["title"] for number in numbers
            if number in grounds and grounds[number]["kind"] in ("실측", "조사")
        }

    supports, opposes = find_places(factor["supports"]), find_places(factor["opposes"])
    if factor["kind"] == "가치":
        state = "자료만으로 정할 수 없음"
    elif len(supports | opposes) < ENOUGH:
        state = "근거 부족"
    else:
        state = "자료 엇갈림" if supports and opposes else "근거 충분"
    return {**factor, "state": state}


# ---------- AI ----------

def make_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=WAIT_SECONDS * 1000))


def ask_ai(api_key: str, rules: str, prompt: str, shape: type[BaseModel]) -> BaseModel:
    """AI에 한 번 묻고, 정해진 모양(shape)에 맞춘 답을 돌려준다."""
    client = make_client(api_key)
    config = types.GenerateContentConfig(
        system_instruction=rules + COMMON_RULES,
        thinking_config=types.ThinkingConfig(thinking_level="low"),
        response_mime_type="application/json",
        response_schema=shape,
    )
    for model in MODELS:
        try:
            reply = client.models.generate_content(model=model, contents=prompt, config=config)
            return shape.model_validate_json(reply.text or "")
        except (errors.APIError, httpx2.TransportError, ValidationError) as error:
            print(f"[{model}] 실패: {error!r}")
            can_try_next = (
                isinstance(error, (httpx2.TimeoutException, ValidationError))
                or getattr(error, "code", None) in TRY_NEXT_CODES
            )
            if not can_try_next or model == MODELS[-1]:
                raise


def explain_error(error: Exception) -> str:
    """오류를 쉬운 말로 바꾼다."""
    if isinstance(error, ValidationError):
        return "AI의 답을 읽지 못했어요. 다시 시도해 주세요."
    if isinstance(error, httpx2.TimeoutException):
        return "제때 답하지 않았어요. 잠시 뒤에 다시 시도해 주세요."
    if isinstance(error, httpx2.TransportError):
        return "AI 서버에 연결하지 못했어요. 인터넷을 확인해 주세요."
    message = getattr(error, "message", None) or ""
    code = getattr(error, "code", None)
    if code in (401, 403) or "API key" in message:
        return "API 키가 맞지 않아요. 왼쪽에서 다시 확인해 주세요."
    if code == 429:
        return "무료 사용량을 다 썼어요. 1분 뒤에 다시 시도하고, 그래도 안 되면 내일 다시 해 주세요."
    if code == 503:
        return "지금 AI 서버가 붐벼요. 잠시 뒤에 다시 시도해 주세요."
    return f"AI 서버가 오류를 보냈어요: {code} {message}"


def write_chat(messages: list[dict]) -> str:
    """AI에 보여 줄 대화 글. 누가 누구에게 한 말인지와 사용자가 공감한 의견을 표시한다."""
    lines = []
    for message in messages:
        if "part" in message:
            lines.append(f"--- {message['part']} ---")
        elif message.get("text"):
            to = f" → {message['to']}의 {message['aim']}" if message.get("to") else ""
            notes = [
                f" ({title}: {message[key]})"
                for title, key in (("받아들일 조건", "condition"), ("입장 수정", "moved"), ("확인 필요", "to_check"))
                if message.get(key)
            ]
            liked = " (사용자가 공감한 의견)" if message.get("liked") else ""
            lines.append(f"[{message['name']}{to}] {message['text']}{''.join(notes)}{liked}")
    return "\n".join(lines)


def write_evidence() -> str:
    return "\n".join(
        f"{number}. {item['claim']} ({item['kind']}, {item['date']}, {get_source(item)['title']}, {item['side']}"
        f"{', 배경 자료라 근거로 세지 않음' if is_background(item) else ''}) "
        f"낸 곳의 이해관계: {item['interest']} 모르는 것: {item['unverified']}"
        for number, item in enumerate(st.session_state.evidence["items"], start=1)
    ) or "(찾지 못함)"


def write_grounds(card: dict) -> str:
    """논증 카드의 근거 칸을 글로 쓴다."""
    return ", ".join(get_label(number) for number in card["근거"]) or "근거 부족 (맞는 자료를 찾지 못함)"


def write_card(card: dict) -> list[tuple[str, str]]:
    """논증 카드를 (칸 이름, 내용)의 목록으로 바꾼다."""
    return [(part, write_grounds(card) if part == "근거" else card[part]) for part in CARD]


def write_issues() -> str:
    return "\n".join(
        f"{one['number']}. [{one['state']}] {one['title']} (사용자 카드의 {one['part']}에 대한 {one['who']}의 반박: {one['text']})"
        + (f" 사용자의 답: {one['answer']}" if one.get("answer") else "")
        for one in st.session_state.issues
    ) or "(아직 없음)"


def write_situation() -> str:
    """토론하는 AI 모두에게 똑같이 주는 상황 설명."""
    state = st.session_state
    lines = [f"토론 질문: {state.question}"]
    if state.check["scope"]:
        lines.append(f"사용자가 문제로 보는 것과 원하는 것: {state.check['scope']}")
    if state.open_points:
        lines.append("사용자가 정하지 않아 임시로 둔 가정: " + ", ".join(state.open_points))
    lines.append("사용자('나')의 지금 논증 카드")
    lines += [f"- {part}: {text or '(비어 있음)'}" for part, text in write_card(get_card())]
    if state.cast:
        lines.append("참가자: " + ", ".join(f"{one['name']}({one['stance']}, {one['interest']})" for one in state.cast))
    lines.append("결론을 좌우할 요소: " + ", ".join(
        f"{one['name']}({one['kind']}, {one['state']}, 중요도 {one.get('weight', '보통')})" for one in state.factors
    ))
    lines.append(f"\n쟁점\n{write_issues()}")
    if state.to_check:
        lines.append("\n확인할 사실 (아직 확인되지 않아 사실처럼 말하면 안 된다)\n" + "\n".join(f"- {one}" for one in state.to_check))
    return "\n".join(lines) + f"\n\n함께 보는 근거\n{write_evidence()}"


def find_new_numbers(text: str, known: str) -> set[str]:
    """근거와 대화 어디에도 없는 숫자를 찾는다. 낱개를 세는 한 자리 수는 넘어간다."""
    def numbers(words: str) -> set[str]:
        return {one.replace(",", "").rstrip(".") for one in re.findall(r"\d[\d,.]*", words)}

    return {one for one in numbers(text) - numbers(known) if len(one) > 1}


def speak(person: dict, api_key: str, situation: str, chat: str, known: str, first: bool) -> dict:
    """이해관계자 한 명이 지금까지의 토론을 읽고 할 말을 정한다."""
    if not api_key:
        return {"name": person["name"], **sample_turn(person["name"]).model_dump(), "strange": ""}
    prompt = (
        f"{situation}\n\n지금까지의 토론 ([나]는 사용자)\n{chat}\n\n이제 {person['name']}의 차례다. {FIRST_ROUND if first else ''}"
    )
    warning = ""
    # known(질문, 근거, 참가자의 말)에 없는 숫자를 말하면 한 번 다시 쓰게 하고, 그래도 남으면 화면에 표시한다.
    for _ in range(2):
        turn = ask_ai(api_key, PERSON_RULES.format(**person), prompt + warning, Turn)
        strange = ", ".join(sorted(find_new_numbers(turn.text, known)))
        if not strange:
            break
        warning = f"\n방금 쓴 답의 숫자 {strange}은(는) 근거에 없다. 그 숫자를 빼고 다시 쓰고, 확인이 필요하면 to_check에 적는다."
    if first:
        turn.to = "나"
    return {"name": person["name"], **turn.model_dump(), "strange": strange}


# ---------- 대화의 상태 ----------

def start_over():
    st.session_state.update(
        stage="question", messages=[], job=None, check=None, question="", open_points=[], evidence=None,
        factors=[], claims=[], draft=None, issues=[], to_check=[], everyone=[], cast=[], round=0, next=[],
        offer=None, review=None, final=None,
    )


def add(**message):
    st.session_state.messages.append(message)


def start_job(kind: str, **details):
    """AI가 할 일을 하나 정해 둔다. 실패하면 남아 있어서 다시 시도할 수 있다."""
    st.session_state.job = {"kind": kind, "error": "", **details}


def retry_job():
    st.session_state.job["error"] = ""


def cancel_job():
    st.session_state.job = None


def say(text: str):
    """사용자가 채팅창에 쓴 말을 지금 단계에 맞게 보낸다."""
    text = text.strip()
    if not text:
        return
    add(name="나", text=text)
    st.session_state.offer = None
    if st.session_state.stage == "question":
        start_job("check")
    elif st.session_state.stage == "evidence":
        start_job("answer")
    else:
        start_job("round", said=text)


def say_typed():
    say(st.session_state.typed)


def confirm_question():
    """질문을 정하고 근거 조사로 넘어간다. 덜 정해졌으면 임시 가정을 함께 남긴다."""
    state = st.session_state
    state.question = state.check["question"]
    state.open_points = state.check["assumptions"] if not is_ready(state.check) else []
    state.stage = "evidence"
    add(part="근거 살펴보기")
    start_job("evidence")


def get_card() -> dict:
    return st.session_state.claims[-1]["card"]


def read_fields() -> dict:
    """입력칸에 지금 쓰여 있는 논증 카드."""
    state = st.session_state
    version = len(state.claims)
    return {
        part: [number for number in get_grounds() if state.get(f"card-{version}-ground-{number}")]
        if part == "근거" else state.get(f"card-{version}-{part}", "").strip()
        for part in CARD
    }


def read_card() -> dict | None:
    """논증 카드를 읽는다. 꼭 필요한 칸이 비었으면 대신 채우지 않고 물어본다."""
    state = st.session_state
    card = read_fields()
    none = state.get(f"card-{len(state.claims)}-none") or not get_grounds()
    if none:
        card["근거"] = []
    for part in ("주장", "근거", "이유"):
        if not card[part] and not (part == "근거" and none):
            st.toast(f"‘{part}’ 칸이 비어 있어요. {CARD[part]}")
            return None
    return card


def change_card(card: dict, why: str, when: str) -> list[str]:
    """달라진 칸이 있으면 새 카드를 남기고, 어느 칸이 바뀌었는지 돌려준다."""
    state = st.session_state
    parts = [part for part in CARD if card[part] != get_card()[part]]
    if parts:
        state.claims.append({"card": card, "why": why, "when": when, "parts": parts})
        state.draft = None
    return parts


def say_card(card: dict, parts: list[str], title: str):
    """카드에 쓴 내용을 내 말풍선으로 남긴다."""
    lines = [f"**{part}** {text or '(비움)'}" for part, text in write_card(card) if part in parts]
    add(name="나", text="\n\n".join([title, *lines]))


def set_claim():
    state = st.session_state
    card = read_card()
    if not card:
        return
    state.claims.append({"card": card, "why": "", "when": "처음", "parts": []})
    state.draft = None
    say_card(card, [part for part in CARD if card[part] or part == "근거"], "내 논증 카드예요.")
    state.stage = "setup"
    start_job("cast")


def fix_card():
    """토론하는 중에 카드를 직접 고친다."""
    state = st.session_state
    card = read_card()
    if not card:
        return
    why = state.card_why.strip()
    parts = change_card(card, why, f"{state.round}라운드 뒤")
    if not parts:
        st.toast("바뀐 칸이 없어요.")
        return
    state.offer = None
    state.card_why = ""
    say_card(card, parts, "논증 카드를 고쳤어요." + (f" {why}" if why else ""))


def start_debate(names: list[str]):
    state = st.session_state
    state.cast = [one for one in state.everyone if one["name"] in names]
    state.stage = "debate"
    start_job("round", said="")


def next_round():
    st.session_state.offer = None
    start_job("round", said="")


def answer_offer(accept: bool):
    """조정자가 알아차린 카드의 변화를 받아들이거나 거절한다."""
    state = st.session_state
    if accept:
        changes = state.offer
        change_card(
            {**get_card(), **{one["part"]: one["text"] for one in changes}},
            ", ".join(dict.fromkeys(one["why"] for one in changes if one["why"])), f"{state.round}라운드 뒤",
        )
    state.offer = None


def start_review():
    st.session_state.offer = None
    st.session_state.stage = "revise"
    start_job("review")


def save_answers():
    """쟁점마다 고른 결과와 이유, 요소의 중요도를 남긴다."""
    state = st.session_state
    for issue in state.issues:
        issue["state"] = state.get(f"issue-{issue['number']}") or issue["state"]
        issue["answer"] = state.get(f"answer-{issue['number']}", "").strip()
    for number, factor in enumerate(state.factors):
        factor["weight"] = state.get(f"weight-{number}") or factor["weight"]


def back_to_debate():
    save_answers()
    st.session_state.stage = "debate"


def finish():
    state = st.session_state
    card = read_card()
    if not card:
        return
    save_answers()
    change_card(card, state.card_why.strip() or "반박을 검토하고 다듬음", "주장 다듬기")
    state.stage = "done"
    start_job("final")


def edit_again():
    st.session_state.stage = "revise"


def toggle_like(number: int):
    message = st.session_state.messages[number]
    message["liked"] = not message.get("liked")


def is_ready(check: dict) -> bool:
    return check["science"] == 2 and check["politics"] == 2


def choose_speakers(text: str) -> list[dict]:
    """'택시기사님'처럼 부르면 그 사람만, 아니면 네 명까지는 모두, 더 많으면 조정자가 고른 세 명이 말한다."""
    cast = st.session_state.cast
    called = [one for one in cast if re.search(rf"{re.escape(one['name'])}\s*(님|에게|께|한테)", text)]
    if called:
        return called
    if len(cast) <= 4 or st.session_state.round == 0:
        return cast
    return [one for one in cast if one["name"] in st.session_state.next][:3] or cast[:3]


# ---------- 화면 조각 ----------

def is_dark() -> bool:
    return st.context.theme.type == "dark"


def show_style():
    colors = COLORS["dark" if is_dark() else "light"]
    variables = "".join(f"--{name}: {value};" for name, value in colors.items())
    st.html(f"<style>:root {{{variables}}}{STYLE}</style>")


def safe(text: str) -> str:
    return html.escape(str(text))


def plain(text: str) -> str:
    """물결표와 달러 기호가 취소선이나 수식으로 바뀌지 않게 한다."""
    return re.sub(r"([~$])", r"\\\1", text)


def find_person(name: str) -> dict:
    """이름으로 얼굴과 설명을 찾는다."""
    state = st.session_state
    for index, one in enumerate(state.everyone):
        if one["name"] == name:
            return {"face": FACES[index % len(FACES)], "role": one["interest"], "stance": one["stance"]}
    experts = state.check["experts"] if state.check else []
    for index, one in enumerate(experts):
        if one["name"] == name:
            return {"face": FACES[-1 - index % len(FACES)], "role": one["field"], "stance": ""}
    return {"face": HOST_FACE, "role": "근거와 의견을 잇는 AI", "stance": ""}


def stance_tag(stance: str) -> str:
    color = {"찬성": "yes", "반대": "no", "검증": "info"}.get(stance, "")
    return f'<span class="tag {color}">{safe(stance)}</span>' if stance else ""


def name_tag(name: str) -> str:
    person = find_person(name)
    return (
        f'<div class="who"><img src="{person["face"]}" alt="">{stance_tag(person["stance"])}'
        f'<b>{safe(name)}</b>{safe(person["role"])}</div>'
    )


def source_link(number: int) -> str:
    source = st.session_state.evidence["sources"][number - 1]
    title = safe(source["title"])
    if not source["url"].startswith("https://"):
        return title
    return f'<a href="{safe(source["url"])}" target="_blank" rel="noopener">{title}</a>'


def used_links(used: list[int]) -> str:
    """말에 쓰인 근거 번호를 자료 링크로 바꾼다."""
    items = st.session_state.evidence["items"] if st.session_state.evidence else []
    links = [
        f"{get_label(number)}: {source_link(items[number - 1]['source'])}"
        for number in dict.fromkeys(used) if 1 <= number <= len(items)
    ]
    return "<br>".join(links)


def show_bar():
    now = STAGES[st.session_state.stage]

    def write_steps(title: str, start: int, end: int) -> str:
        return f'<div class="steps"><b>{title}</b>' + "".join(
            f'<span class="{"now" if index == now else "past" if index < now else ""}">{index + 1} {STEPS[index]}</span>'
            for index in range(start, end)
        ) + "</div>"

    with st.container(key="bar"):
        st.html(f'<div class="bar"><b>{TITLE}</b>{write_steps("1단계", 0, FIRST_STEPS)}{write_steps("2단계", FIRST_STEPS, len(STEPS))}</div>')


def show_welcome():
    st.html(
        f'<div class="welcome"><img src="{SCENE}" alt="말풍선 세 개 그림">'
        f"<h1>{HEADLINE}</h1><p>{SUBTITLE}</p></div>"
    )
    first, *others = STARTERS
    with st.container(key="start", horizontal_alignment="center"):
        st.button(first, on_click=say, args=(first,))
    with st.container(key="starters", horizontal=True, horizontal_alignment="center"):
        for text in others:
            st.button(text, on_click=say, args=(text,))
    st.html(
        '<div class="flow"><div><b>1단계</b>질문을 좁히고, 자료를 보고, 내 주장을 세워요</div>'
        "<div><b>2단계</b>이해관계자와 토론하고, 주장을 고쳐 결론을 내요</div></div>"
    )


def show_proofs(items: list[tuple[int, dict]]):
    """전문가 한 명이 찾은 근거들."""
    side_colors = {"찬성 쪽": "yes", "반대 쪽": "no"}
    st.html("".join(
        f'<div class="proof"><span class="tag info">{get_label(number)}</span><span class="tag">{safe(item["kind"])}</span>'
        f'<span class="tag {side_colors.get(item["side"], "")}">{safe(item["side"])}</span><br>'
        f'{safe(item["claim"])}<div class="meta">출처: {source_link(item["source"])} ({safe(item["date"])})<br>'
        f'낸 곳의 이해관계: {safe(item["interest"])}<br>믿을 만한가: {safe(item["trust"])}<br>'
        f'아직 모르는 것: {safe(item["unverified"])}</div></div>'
        for number, item in items
    ))


def show_message(message: dict, number: int):
    if "part" in message:
        st.html(f'<div class="part">{safe(message["part"])}</div>')
        return
    if message["name"] == "나":
        with st.container(key=f"mine-{number}"):
            st.markdown(plain(message["text"]))
        return
    with st.container(key=f"bot-{number}"):
        st.html(name_tag(message["name"]))
        fill_bubble(message)
        if message.get("round"):
            liked = message.get("liked")
            with st.container(key=f"{'picked' if liked else 'pick'}-{number}"):
                st.button("✓ 공감한 의견" if liked else "이 의견에 공감",
                          key=f"like-{number}", on_click=toggle_like, args=(number,))


def fill_bubble(message: dict):
    """말풍선 안쪽: 누구에게 하는 말인지, 내용, 쓴 근거, 입장 변화."""
    if message.get("to"):
        to = "내 카드" if message["to"] == "나" else message["to"]
        what = f"{to}에 동의" if message["aim"] == "동의" else f"{to}의 ‘{message['aim']}’에 반박"
        st.html(f'<div class="meta">↪ {safe(what)}<br>들은 말: {safe(message["heard"])}</div>')
    if message.get("text"):
        st.markdown(plain(message["text"]))
    if message.get("proofs"):
        show_proofs(message["proofs"])
    notes = []
    if message.get("moved"):
        notes.append(f'<span class="tag info">입장 수정</span>{safe(message["moved"])}')
    if message.get("condition"):
        notes.append(f"받아들일 조건: {safe(message['condition'])}")
    if message.get("to_check"):
        notes.append(f"확인 필요: {safe(message['to_check'])}")
    if message.get("strange"):
        notes.append(f'<span class="tag no">근거에 없는 숫자</span>{safe(message["strange"])}')
    if message.get("used"):
        notes.append(used_links(message["used"]))
    if any(notes):
        st.html(f'<div class="meta">{"<br>".join(note for note in notes if note)}</div>')


def root_line() -> str:
    """위에서 아래로 이어지는 뿌리 선."""
    color = COLORS["dark" if is_dark() else "light"]["blue"]
    return f'<img class="root" src="{picture(240, 26, f"""<path d="M120 0C120 14 112 12 120 26" fill="none" stroke="{color}" stroke-width="4"/>""")}" alt="">'


def card_rows(card: dict, skip: str = "", links: bool = False) -> str:
    """논증 카드를 칸마다 한 줄씩 보여 준다. links를 켜면 근거의 내용과 자료 링크까지 쓴다."""
    items = st.session_state.evidence["items"]
    rows = []
    for part, text in write_card(card):
        text = safe(text) or '<span class="meta">아직 비어 있어요</span>'
        if part == "근거" and links and card["근거"]:
            text = "<br>".join(
                f'{safe(items[number - 1]["claim"])} <span class="meta">({source_link(items[number - 1]["source"])})</span>'
                for number in card["근거"]
            )
        if part != skip:
            rows.append(f"<div><b>{part}</b><span>{text}</span></div>")
    return f'<div class="rows">{"".join(rows)}</div>'


def issue_tag(state: str) -> str:
    color = {"해결됨": "yes", OPEN: "info"}.get(state, "")
    return f'<span class="tag {color}">{state}</span>'


def show_panel():
    """오른쪽에 떠 있는 창. 처음에는 시작 조건을, 그다음부터는 주장의 변화와 결정 요소를 보여 준다."""
    state = st.session_state
    parts = []
    if state.stage == "question":
        check = state.check or {"science": 0, "politics": 0, "science_reason": "", "politics_reason": "", "question": ""}
        parts.append("<b>토론 시작 조건</b><small>둘 다 2점이면 시작할 수 있어요</small>")
        for title, key in (("과학적 구체화", "science"), ("정치적 구체화", "politics")):
            bars = "".join(f'<i class="{"on" if check[key] > step else ""}"></i>' for step in range(2))
            parts.append(
                f'<div class="level"><span>{title}</span><span>{check[key]} / 2</span></div><div class="bar2">{bars}</div>'
                f'<div class="why">{safe(check[f"{key}_reason"])}</div>'
            )
        if check["question"]:
            parts.append(f'<h5>지금까지의 질문</h5><div class="why">{safe(check["question"])}</div>')
        if check.get("scope"):
            parts.append(f'<h5>내가 문제로 보는 것</h5><div class="why">{safe(check["scope"])}</div>')
    else:
        parts.append(f'<b>내 주장의 변화</b><small>{max(len(state.claims) - 1, 0)}번 바뀌었어요</small>')
        chain = [f'<div class="ask">{safe(state.question)}</div>']
        for index, claim in enumerate(state.claims):
            last = index == len(state.claims) - 1
            changed = f" · {safe(', '.join(claim['parts']))} 고침" if claim["parts"] else ""
            why = f"<br>{safe(claim['why'])}" if claim["why"] else ""
            chain.append(
                f'{root_line()}<div class="said {"now" if last else "old"}"><small>{safe(claim["when"])}{changed}{why}</small>'
                f'{safe(claim["card"]["주장"])}</div>'
            )
        parts.append("".join(chain))
        if state.claims:
            parts.append(f"<h5>내 논증 카드</h5>{card_rows(get_card(), skip='주장')}")
        if state.issues:
            parts.append("<h5>쟁점</h5>")
        for issue in state.issues:
            parts.append(
                f'<div class="thing"><b>{safe(issue["title"])}</b>{issue_tag(issue["state"])}'
                f'<div class="why">{safe(issue["who"])}, ‘{issue["part"]}’ 칸에 반박</div></div>'
            )
        liked = [message["name"] for message in state.messages if message.get("liked")]
        if liked:
            parts.append(f'<h5>공감한 의견</h5><div class="why">{safe(", ".join(liked))}</div>')
        if state.factors:
            parts.append("<h5>결정하는 요소</h5>")
        for factor in state.factors:
            weight = f'<span class="tag info">중요도 {factor["weight"]}</span>' if factor.get("weight") else ""
            parts.append(
                f'<div class="thing"><b>{safe(factor["name"])}</b><span class="tag">{factor["kind"]}</span>{weight}'
                f'<div class="why">{factor["state"]} · {safe(factor.get("note") or factor.get("why") or "")}</div></div>'
            )
        if state.to_check:
            points = "<br>".join(f"· {safe(one)}" for one in state.to_check)
            parts.append(f'<h5>확인할 사실</h5><div class="why">{points}</div>')
        if state.open_points:
            points = "<br>".join(safe(point) for point in state.open_points)
            parts.append(f'<h5>임시로 정해 둔 가정</h5><div class="why">{points}</div>')
    with st.container(key="path"):
        st.html(f'<div class="path"><div class="inner">{"".join(parts)}</div></div>')


# ---------- AI가 할 일 ----------

DOTS = '<div class="dots" role="status" aria-label="입력 중"><i></i><i></i><i></i></div>'


def run_check(job: dict, api_key: str):
    state = st.session_state
    turns = sum(message.get("name") == "나" for message in state.messages)
    before = f"\n\n바로 앞까지 정해진 질문: {state.check['question']}" if state.check else ""
    check = sample_check(turns) if not api_key else ask_ai(
        api_key, START_RULES, f"지금까지의 문답\n{write_chat(state.messages)}{before}", Check
    )
    state.check = {**check.model_dump(), "science": min(max(check.science, 0), 2), "politics": min(max(check.politics, 0), 2)}
    add(name=HOST, text=check.reply)
    if check.wants_start:
        confirm_question()


def run_evidence(job: dict, api_key: str):
    state = st.session_state
    experts = [Expert(**one) for one in state.check["experts"]]
    state.evidence = find_evidence(api_key, state.question, experts, state.check)
    state.factors = [rate_factor(one) for one in state.evidence["factors"]]
    state.to_check = state.evidence["to_check"]
    start = f"토론할 질문은 “{state.question}”이에요."
    if state.open_points:
        start += " 아직 정하지 않은 것은 임시 가정으로 두고, 토론하면서 함께 정해요."
    add(name=HOST, text=f"{start}\n\n{state.evidence['background']}")
    numbered = list(enumerate(state.evidence["items"], start=1))
    for name in dict.fromkeys(item["expert"] for _, item in numbered):
        proofs = [one for one in numbered if one[1]["expert"] == name]
        add(name=name, proofs=proofs, text="")
    text = f"{state.evidence['note']}위의 자료를 먼저 읽어 보고, 궁금한 것은 아래 채팅창에서 더 물어보세요. 다 봤으면 아래 논증 카드를 채워 주세요. 토론하면서 바꿔도 괜찮아요."
    if state.to_check:
        text += "\n\n**근거에서 뺀 이야기** 출처를 확인하지 못했어요.\n" + "\n".join(f"- {one}" for one in state.to_check)
    add(name=HOST, text=text)


def run_answer(job: dict, api_key: str):
    state = st.session_state
    answer = Answer(name=state.check["experts"][0]["name"], text="(연습 모드) 여기에 전문가의 답이 나와요.", used=[1]) if not api_key else ask_ai(
        api_key, EXPERT_RULES,
        f"질문: {state.question}\n전문가: {', '.join(one['name'] for one in state.check['experts'])}\n\n근거\n{write_evidence()}"
        f"\n\n대화\n{write_chat(state.messages)}",
        Answer,
    )
    add(**answer.model_dump())


def run_cast(job: dict, api_key: str):
    state = st.session_state
    cast = SAMPLE_CAST if not api_key else ask_ai(
        api_key,
        CAST_RULES.format(criteria="\n".join(f"- {name}: {text}" for name, text in CRITERIA.items())),
        write_situation(),
        Cast,
    )
    people = {one.name: one.model_dump() for one in cast.people}
    state.everyone = list(people.values())


def run_round(job: dict, api_key: str):
    """참가자들이 두 명씩 차례로 말하고, 조정자가 정리한다. 뒤에 말하는 사람은 앞 사람의 말을 읽고 반박한다."""
    state = st.session_state
    said = job["said"]
    speakers = choose_speakers(said)
    number = state.round + 1
    # 카드를 직접 고친 것도 반박에 답한 것으로 본다.
    answered = number > 1 and state.messages[-1].get("name") == "나"
    title = f"{number}라운드 · {'쟁점 확인' if number == 1 else '주고받기'}"
    messages = state.messages + [{"part": title}]
    if not said:
        st.html(f'<div class="part">{title}</div>')
    situation = write_situation()
    count = len(messages)
    # 다시 시도할 때 이미 받은 답은 그대로 쓴다.
    replies = job.setdefault("replies", [])
    for start in range(0, len(speakers), 2):
        pair = speakers[start:start + 2]
        slots = []
        for offset, person in enumerate(pair):
            with st.container(key=f"bot-new-{count + start + offset}"):
                st.html(name_tag(person["name"]))
                slots.append(st.empty())
        for slot in slots:
            slot.html(DOTS)
        if len(replies) < start + len(pair):
            chat = write_chat(messages + replies[:start])
            known = "\n".join([state.question, write_evidence()] + [
                one["text"] for one in messages + replies[:start] if one.get("text") and one["name"] != HOST
            ])
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(speak, person, api_key, situation, chat, known, number == 1) for person in pair]
                replies[start:] = [{**one.result(), "round": number} for one in jobs]
        for slot, reply in zip(slots, replies[start:]):
            with slot.container():
                fill_bubble(reply)
    with st.container(key="bot-new-host"):
        st.html(name_tag(HOST))
        st.html(DOTS)
    summary = sample_summary(said) if not api_key else ask_ai(
        api_key, HOST_RULES,
        f"{situation}\n\n지금까지의 토론 ([나]는 사용자)\n{write_chat(messages + replies)}\n\n이제 조정자의 차례다."
        + ("" if said else " 이번 라운드에는 사용자가 말하지 않았으니 changes는 빈 목록으로 둔다."),
        Summary,
    )
    # 여기까지 모두 성공했을 때만 기록해서, 실패한 라운드가 반쯤 남지 않게 한다.
    lines = [("모두 인정하는 사실", summary.agreed), ("더 확인할 사실", summary.facts),
             ("가치가 갈리는 점", summary.values), ("생각해 볼 질문", summary.question)]
    text = "\n\n".join(f"**{title}** {line}" for title, line in lines if line)
    mine = messages.pop(-2) if said else None  # 내 말이 라운드 제목 아래에 오게 한다.
    state.messages = messages + ([mine] if mine else []) + replies + [{"name": HOST, "text": text}]
    state.round = number
    state.factors = keep_weights([rate_factor(one.model_dump()) for one in summary.factors])
    state.issues = update_issues(summary.issues, answered or any(one["moved"] for one in replies))
    state.to_check = list(dict.fromkeys(
        state.to_check + [f"{one['name']}의 말에 나온 숫자 {one['strange']}의 출처" for one in replies if one["strange"]]
        + ([summary.facts] if summary.facts else [])
    ))[-8:]
    state.open_points = summary.open_points if state.open_points else []
    state.next = summary.next
    changes = [one.model_dump() for one in summary.changes if one.text and one.text != get_card()[one.part]]
    if said and changes:
        state.offer = changes


def update_issues(found: list[Issue], answered: bool) -> list[dict]:
    """쟁점 목록을 고친다. 조정자가 빠뜨린 쟁점도 지우지 않고, 아무도 답하지 않았으면 결과를 바꾸지 않는다."""
    issues = {one["number"]: one for one in st.session_state.issues}
    for one in found:
        old = issues.get(one.number)
        number = one.number if old else len(issues) + 1
        kept = {} if answered else {"state": old["state"], "why": old["why"]} if old else {"state": OPEN, "why": ""}
        issues[number] = {"answer": "", **(old or {}), **one.model_dump(), "number": number, **kept}
    return list(issues.values())


def keep_weights(factors: list[dict]) -> list[dict]:
    """요소 목록이 바뀌어도 전에 정한 중요도는 남긴다."""
    old = {one["name"]: one["weight"] for one in st.session_state.factors if one.get("weight")}
    return [{**one, "weight": old[one["name"]]} if one["name"] in old else one for one in factors]


def run_review(job: dict, api_key: str):
    state = st.session_state
    review = SAMPLE_REVIEW if not api_key else ask_ai(
        api_key, REVIEW_RULES, f"{write_situation()}\n\n토론\n{write_chat(state.messages)}", Review
    )
    state.review = review.model_dump()
    suggested = {one["name"]: one for one in state.review["weights"]}
    state.factors = [
        {**one, "weight": suggested[one["name"]]["weight"], "note": suggested[one["name"]]["why"]}
        if one["name"] in suggested else {**one, "weight": one.get("weight", "보통")}
        for one in state.factors
    ]


def run_final(job: dict, api_key: str):
    state = st.session_state
    final = SAMPLE_FINAL if not api_key else ask_ai(
        api_key, FINAL_RULES,
        f"{write_situation()}\n\n토론\n{write_chat(state.messages)}\n\n사용자의 최종 결론: {get_card()['주장']}",
        Final,
    )
    state.final = final.model_dump()


JOBS = {
    "check": (run_check, "질문을 읽고 있어요"),
    "evidence": (run_evidence, "전문가들이 근거를 찾고 있어요. 30초쯤 걸릴 수 있어요"),
    "answer": (run_answer, "근거를 다시 보고 있어요"),
    "cast": (run_cast, "토론에 필요한 이해관계자를 고르고 있어요"),
    "round": (run_round, "토론하고 있어요"),
    "review": (run_review, "반론과 근거를 검토하고 있어요"),
    "final": (run_final, "결론을 근거와 함께 정리하고 있어요"),
}


def do_job(api_key: str):
    """정해 둔 일을 한다. 실패하면 이유와 다시 시도 버튼을 보여 준다."""
    job = st.session_state.job
    if not job["error"]:
        run, waiting = JOBS[job["kind"]]
        try:
            with st.spinner(waiting):
                run(job, api_key)
        except (errors.APIError, httpx2.TransportError, ValidationError) as error:
            job["error"] = explain_error(error)
        else:
            # 일이 끝나면서 다음 일을 정해 두었을 수도 있다.
            if st.session_state.job is job:
                st.session_state.job = None
        st.rerun()
    st.error(job["error"])
    with st.container(key="retry", horizontal=True):
        st.button("다시 시도", on_click=retry_job)
        if job["kind"] in ("check", "answer", "round"):
            st.button("그만두기", on_click=cancel_job)


# ---------- 단계마다 다른 아래쪽 화면 ----------

def show_question_controls():
    check = st.session_state.check
    if not check:
        return
    if is_ready(check):
        st.html(f'<div class="card"><h3>토론할 질문이 정해졌어요</h3>{safe(check["question"])}</div>')
        with st.container(key="go"):
            st.button("이 질문으로 시작하기", on_click=confirm_question, width="stretch")
        st.caption("더 다듬고 싶으면 아래 채팅창에 이어서 쓰세요.")
        return
    with st.container(key="next", horizontal=True):
        for option in dict.fromkeys(check["options"]):
            st.button(plain(option), key=f"option-{option}", on_click=say, args=(option,))
    with st.expander("질문이 덜 정해졌지만 바로 시작할래요"):
        points = "\n".join(f"- {plain(point)}" for point in check["assumptions"]) or "- 없음"
        st.markdown(f"**지금 질문:** {plain(check['question'])}\n\n**임시로 정해 둘 가정**\n{points}")
        st.button("지금 바로 시작하기", on_click=confirm_question)


def show_card_fields():
    """논증 카드의 입력칸. 다른 일을 하는 동안 쓰던 글이 사라지지 않게 draft에 남긴다."""
    state = st.session_state
    version = len(state.claims)
    now = state.draft or (get_card() if state.claims else {part: [] if part == "근거" else "" for part in CARD})
    grounds = get_grounds()
    none = f"card-{version}-none"
    if none not in state:
        state[none] = now.get("none", bool(state.claims) and not now["근거"])
    for part, ask in CARD.items():
        if part != "근거":
            key = f"card-{version}-{part}"
            if key not in state:
                state[key] = now[part]
            later = " (나중에 채워도 돼요)" if part in ("한계", "바뀔 조건") else ""
            st.text_area(f"{part}: {ask}{later}", key=key, height=68)
            continue
        if not grounds:
            st.caption("근거: 고를 수 있는 자료가 없어서 ‘근거 부족’으로 표시해요. 토론에서 확인할 사실로 다뤄요.")
            continue
        with st.container(key="grounds", gap="xsmall"):
            st.markdown(f"{part}: {ask}")
            for number, item in grounds.items():
                key = f"card-{version}-ground-{number}"
                if key not in state:
                    state[key] = number in now["근거"]
                st.checkbox(f"{get_label(number)}. {plain(item['claim'])}", key=key, disabled=state[none])
            st.checkbox("맞는 근거를 찾지 못했어요 (‘근거 부족’으로 표시해요)", key=none)
    state.draft = {**read_fields(), "none": state[none]}


def show_claim_form():
    with st.container(border=True):
        st.markdown("**내 논증 카드**")
        st.caption("AI는 빈칸을 대신 채우지 않아요. 주장, 근거, 이유를 채우면 토론으로 넘어가요.")
        show_card_fields()
        with st.container(key="go"):
            st.button("이 카드로 토론 준비하기", on_click=set_claim, width="stretch")


def show_setup():
    """토론 참여자 구성을 고르는 화면."""
    everyone = st.session_state.everyone
    with st.container(border=True):
        st.markdown("#### 토론 참여자 구성")
        mode = st.radio("구성", list(MODES), captions=list(MODES.values()), label_visibility="collapsed")
        st.divider()
        if mode == "사용자 지정 모드":
            names = [
                one["name"] for index, one in enumerate(everyone)
                if st.checkbox(f"**{plain(one['name'])}** · {plain(one['interest'])}", value=index < 5, key=f"cast-{index}")
            ]
        else:
            people = everyone
            if mode == "간소화 모드":
                first = {}
                for one in everyone:
                    first.setdefault(one["stance"], one)
                people = [first[stance] for stance in ("찬성", "반대", "조건부", "검증") if stance in first]
            names = [one["name"] for one in people]
            st.html("".join(
                f'<div class="role">{stance_tag(one["stance"])}<b>{safe(one["name"])}</b>'
                f'<span class="meta">{safe(one["interest"])}</span></div>' for one in people
            ))
        with st.expander("왜 이 사람들이에요?"):
            for one in everyone:
                st.caption(f"**{plain(one['name'])}** ({', '.join(one['criteria'])}): {plain(one['reason'])}")
        st.caption("조정자 AI는 모든 모드에 기본으로 참여해요.")
        with st.container(key="go"):
            st.button("선택한 구성으로 토론 시작", on_click=start_debate, args=(names,),
                      disabled=len(names) < 2, width="stretch")
        if len(names) < 2:
            st.caption("두 명 이상 골라 주세요.")


def show_debate_controls():
    state = st.session_state
    if state.offer:
        rows = "".join(
            f'<div><b>{one["part"]}</b><span>{safe(one["text"])}'
            f'{f"""<br><span class="meta">{safe(one["why"])}</span>""" if one["why"] else ""}</span></div>'
            for one in state.offer
        )
        st.html(f'<div class="card"><h3>내 논증 카드가 이렇게 바뀌었나요?</h3><div class="rows">{rows}</div></div>')
        with st.container(key="offer", horizontal=True):
            st.button("네, 바뀌었어요", on_click=answer_offer, args=(True,))
            st.button("아니요, 그대로예요", on_click=answer_offer, args=(False,))
    waiting = [one for one in state.issues if one["state"] == OPEN]
    if waiting:
        rows = "".join(f'<li><b>{safe(one["title"])}</b> ({safe(one["who"])}): {safe(one["text"])}</li>' for one in waiting)
        st.html(f'<div class="card"><h3>아직 답하지 않은 반박</h3><ul>{rows}</ul>'
                '<div class="meta">받아들이면 카드를 고치고, 받아들이지 않으면 채팅창에 이유를 써 보세요.</div></div>')
    elif state.issues:
        st.html('<div class="card"><h3>모든 반박에 답했어요</h3>새 반박이 없으면 이제 결론을 내도 좋아요.</div>')
    with st.expander("내 논증 카드 고치기"):
        show_card_fields()
        st.text_input("무엇 때문에 고쳤나요? (비워도 돼요)", key="card_why")
        st.button("카드 고치기", on_click=fix_card)
    with st.container(key="next", horizontal=True):
        st.button("서로 더 반박하게 하기", on_click=next_round)
        st.button("내 주장 다듬기로 가기", on_click=start_review)
    st.caption("질문이나 반론은 아래 채팅창에 쓰세요. ‘"
               f"{plain(state.cast[0]['name'])}님’처럼 부르면 그 사람만 답해요.")


def show_review():
    state = st.session_state
    if state.issues:
        with st.container(border=True):
            st.markdown("**쟁점마다 결과 정하기**")
            st.caption("반박을 받아들였으면 ‘해결됨’을 고르고 아래 카드를 고쳐 주세요. 받아들이지 않으면 이유를 써 주세요. 합의하지 못해도 괜찮아요.")
            for issue in state.issues:
                st.html(f'<div class="issue"><span class="tag info">{issue["part"]}</span><b>{safe(issue["title"])}</b>'
                        f'<div class="meta">{safe(issue["who"])}: {safe(issue["text"])}</div></div>')
                key, answer = f"issue-{issue['number']}", f"answer-{issue['number']}"
                if key not in state:
                    state[key] = issue["state"] if issue["state"] in RESULTS else None
                if answer not in state:
                    state[answer] = issue["answer"]
                st.segmented_control("결과", RESULTS, key=key, label_visibility="collapsed")
                st.text_input("이유", key=answer, label_visibility="collapsed", placeholder="왜 그렇게 정했나요?")
    ratings = "".join(
        f'<li><b>{safe(one["name"])}</b> <span class="tag">{one["strength"]}</span>{safe(one["why"])}</li>'
        for one in state.review["ratings"]
    )
    with st.expander("근거와 논리로 본 참가자 주장의 힘"):
        st.html(f'<div class="ratings"><ul>{ratings}</ul></div>')
    with st.container(border=True):
        st.markdown("**무엇을 더 중요하게 볼까요?**")
        st.caption("조정자가 제안한 중요도예요. 내 생각에 맞게 바꾸세요.")
        for number, factor in enumerate(state.factors):
            if f"weight-{number}" not in state:
                state[f"weight-{number}"] = factor["weight"]
            st.segmented_control(plain(factor["name"]), WEIGHTS, key=f"weight-{number}")
    with st.container(border=True):
        st.markdown("**내 논증 카드 고쳐 쓰기**")
        st.caption("받아들인 반박은 카드에 넣어 주세요. 이 카드의 주장이 최종 결론이 돼요.")
        show_card_fields()
        st.text_input("무엇 때문에 고쳤나요? (비워도 돼요)", key="card_why")
        with st.container(key="go"):
            st.button("이 카드로 최종 결론 내리기", on_click=finish, width="stretch")
    st.button("토론으로 돌아가기", on_click=back_to_debate)


def show_final():
    state = st.session_state
    final = state.final

    def bullets(lines: list[str]) -> str:
        return "<ul>" + "".join(f"<li>{line}</li>" for line in lines) + "</ul>"

    solved = [
        safe(one["title"]) + (f' <span class="meta">{safe(one["answer"] or one["why"])}</span>' if one["answer"] or one["why"] else "")
        for one in state.issues if one["state"] == "해결됨"
    ]
    changed = [
        f'‘{safe(", ".join(one["parts"]))}’ 칸 <span class="meta">{safe(one["when"])}{", " if one["why"] else ""}{safe(one["why"])}</span>'
        for one in state.claims[1:]
    ]
    sections = [
        ("고친 칸과 이유", changed or ["처음 카드를 그대로 지켰어요."]),
        ("해결된 쟁점", solved),
        ("확인할 사실", [safe(line) for line in final["unknowns"]]),
        ("받아들이지 않은 반대 의견", [safe(line) for line in final["dissent"]]),
        ("해결 방안", [safe(line) for line in final["solutions"]]),
        ("누가 무엇을 책임지나", [safe(line) for line in final["duties"]]),
    ]
    st.html(
        f'<div class="card result"><h3>내 최종 결론</h3><div class="big">{safe(get_card()["주장"])}</div>'
        + card_rows(get_card(), skip="주장", links=True)
        + "".join(f"<h4>{title}</h4>{bullets(lines)}" for title, lines in sections if lines) + "</div>"
    )
    with st.container(key="go"):
        st.download_button("대화와 결론 저장하기", write_record(), file_name="토론기록.md", mime="text/markdown", width="stretch")
    with st.container(key="next", horizontal=True):
        st.button("결론 다시 고치기", on_click=edit_again)
        st.button("새 질문으로 시작하기", on_click=start_over)


def write_record() -> str:
    """라운드를 비교하고 평가할 수 있게 전체 대화를 글로 남긴다."""
    state = st.session_state
    lines = [f"# {state.question}", "", "## 내 논증 카드의 변화"]
    for index, one in enumerate(state.claims, start=1):
        changed = f", {', '.join(one['parts'])} 고침" if one["parts"] else ""
        lines.append(f"{index}. {one['when']}{changed}" + (f" / 무엇 때문에: {one['why']}" if one["why"] else ""))
        lines += [f"   - {part}: {text or '(비어 있음)'}" for part, text in write_card(one["card"])]
    lines += ["", "## 쟁점"]
    lines += [
        f"- [{one['state']}] {one['title']} (‘{one['part']}’ 칸에 대한 {one['who']}의 반박): {one['text']}"
        + (f" / 내 답: {one['answer']}" if one["answer"] else "")
        for one in state.issues
    ]
    lines += ["", "## 확인할 사실"] + [f"- {one}" for one in state.to_check]
    lines += ["", "## 결정하는 요소"]
    lines += [f"- {one['name']} ({one['kind']}, {one['state']}, 중요도 {one.get('weight', '보통')})" for one in state.factors]
    lines += ["", "## 근거"]
    for number, item in enumerate(state.evidence["items"], start=1):
        source = get_source(item)
        kind = "배경 자료" if is_background(item) else item["kind"]
        lines.append(f"{number}. {item['claim']} ({kind}, {item['date']}, {item['side']}) {source['title']} {source['url']}".rstrip())
        lines.append(f"   - 낸 곳의 이해관계: {item['interest']} / 신뢰성: {item['trust']} / 모르는 것: {item['unverified']}")
    lines += ["", "## 최종 결론"] + [f"- {part}: {text or '(비어 있음)'}" for part, text in write_card(get_card())]
    for title, key in (("확인할 사실", "unknowns"), ("받아들이지 않은 반대 의견", "dissent"), ("해결 방안", "solutions"), ("책임", "duties")):
        lines += ["", title] + [f"- {line}" for line in state.final[key]]
    lines += ["", "## 라운드 평가", "- [ ] 근거의 출처와 검증 범위를 제대로 제시했는가?",
              "- [ ] 상대 주장의 핵심을 이해하고 근거를 통해 반박했는가?",
              "- [ ] 사실적 불확실성과 이해관계의 차이를 고려해 최종 결론을 도출했는가?", "", "## 전체 대화", write_chat(state.messages)]
    return "\n".join(lines)


# ---------- 화면 ----------

st.set_page_config(page_title=TITLE, page_icon="💬")
show_style()

if "messages" not in st.session_state:
    start_over()

with st.sidebar:
    st.subheader(TITLE)
    st.button("새 대화", on_click=start_over, width="stretch")
    # 키를 바꾸면 새로 시작해서, 연습 모드의 가짜 답변이 진짜 AI에 전달되지 않게 한다.
    typed_key = st.text_input(
        "API 키",
        type="password",
        help="이 화면에서만 쓰고 파일에 저장하지 않아요.",
        on_change=start_over,
    )
    api_key = typed_key.strip() or os.environ.get("GEMINI_API_KEY", "")
    st.caption("🟢 AI 연결됨" if api_key else "⚪ 연습 모드: 무엇을 써도 자율주행 택시 예시가 나와요. 키를 넣으면 진짜 AI가 답해요.")
    st.caption("참가자는 모두 AI가 연기하는 가상의 사람이에요.")
    st.caption("AI가 AI에 대해 말하는 거라 AI에 유리하게 말할 수 있어요. 출처를 꼭 확인하세요.")
    if st.session_state.evidence and st.session_state.evidence["entry"]:
        st.caption("구글 검색어")
        st.html(st.session_state.evidence["entry"])

state = st.session_state
if state.messages:
    show_bar()
    show_panel()
    for number, message in enumerate(state.messages):
        show_message(message, number)
else:
    st.space("medium")
    show_welcome()

placeholders = {
    "question": "궁금한 것이나 답을 써 보세요",
    "evidence": "근거에 대해 더 물어보세요",
    "debate": "질문이나 반론을 써 보세요",
}
st.chat_input(
    placeholders.get(state.stage, "위 화면에서 골라 주세요"),
    key="typed",
    on_submit=say_typed,
    disabled=bool(state.job) or state.stage not in placeholders,
)

if state.job:
    do_job(api_key)
elif state.stage == "question":
    show_question_controls()
elif state.stage == "evidence":
    show_claim_form()
elif state.stage == "setup":
    show_setup()
elif state.stage == "debate":
    show_debate_controls()
elif state.stage == "revise":
    show_review()
else:
    show_final()
