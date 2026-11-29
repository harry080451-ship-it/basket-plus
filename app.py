from pathlib import Path
import re

import pandas as pd
import streamlit as st
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


ALIASES = {
    '빵': 'BREAD', '우유': 'MILK', '버터': 'BUTTER',
    '비스킷': 'BISCUIT', '초콜릿': 'CHOCOLATE', '커피': 'COFFEE',
    '차': 'TEA', '물': 'WATER', '잼': 'JAM', '설탕': 'SUGER',
}
WELCOME = (
    '구매할 상품을 알려주세요. 예를 들어 `빵, 우유`를 입력하면 '
    '장바구니에 추가하고 함께 구매된 상품을 추천합니다.\n\n'
    '`추가 버터`, `삭제 우유`, `추천`, `목록`, `초기화`도 사용할 수 있습니다.'
)


@st.cache_data
def load_rules():
    # Colab의 드라이브 경로 대신 앱 파일 옆의 CSV를 읽습니다.
    groceries = pd.read_csv(
        Path(__file__).with_name('GroceryStoreDataSet.csv'),
        names=['Transaction']
    )
    transactions = list(groceries['Transaction'].apply(
        lambda x: sorted(x.split(','))
    ))
    encoder = TransactionEncoder().fit(transactions)
    onehot = pd.DataFrame(
        encoder.transform(transactions), columns=encoder.columns_
    )
    frequent_products = apriori(
        onehot, min_support=0.1, max_len=3, use_colnames=True
    )
    rules = association_rules(
        frequent_products, metric='lift', min_threshold=1
    )
    rules = rules[
        (rules['confidence'] >= 0.5)
        & (rules['lift'] > 1)
        & (rules['consequents'].apply(len) == 1)
    ].copy()
    rules['조건상품'] = rules['antecedents'].apply(
        lambda x: ', '.join(sorted(x))
    )
    rules['추천상품'] = rules['consequents'].apply(
        lambda x: ', '.join(sorted(x))
    )
    rules = rules.sort_values(
        ['lift', 'confidence', 'support', '추천상품', '조건상품'],
        ascending=[False, False, False, True, True]
    )
    return rules, list(encoder.columns_), len(transactions)


def recommend(basket, rules):
    recommendations = rules[
        rules['antecedents'].apply(lambda x: x.issubset(basket))
        & rules['consequents'].apply(lambda x: x.isdisjoint(basket))
    ].copy()
    return recommendations.drop_duplicates(subset='추천상품').head(3)


def recommendation_text(basket, rules, transaction_count):
    if not basket:
        return '먼저 상품을 담아주세요. 예를 들어 `빵, 우유`를 입력하세요.'
    result = recommend(basket, rules)
    if result.empty:
        return '현재 장바구니에 대해 기준을 만족하는 추가 추천이 없습니다.'
    lines = ['함께 구매할 상품을 추천합니다.']
    for _, row in result.iterrows():
        condition_count = round(row['antecedent support'] * transaction_count)
        together_count = round(row['support'] * transaction_count)
        lines.append(
            f"- **{row['추천상품']}**\n"
            f"  조건 상품 {row['조건상품']} 구매 {condition_count}건 중 "
            f"{together_count}건에서 함께 구매했습니다. "
            f"신뢰도 {row['confidence']:.1%}, "
            f"향상도 {row['lift']:.2f}, 지지도 {row['support']:.1%}."
        )
    return '\n\n'.join(lines)


def respond(message, basket, rules, products, transaction_count):
    # 새 집합으로 계산하여 잘못된 입력이 기존 장바구니를 바꾸지 않게 합니다.
    current = set(basket)
    message = message.strip()
    if message == '추천':
        return current, recommendation_text(current, rules, transaction_count)
    if message == '목록':
        return current, '사용 가능한 상품\n\n' + ', '.join(products)
    if message == '초기화':
        return set(), '장바구니를 비웠습니다. 새로운 상품을 입력해주세요.'
    action, content = '추가', message
    match = re.match(r'^(추가|삭제)\s+(.+)$', message)
    if match:
        action, content = match.groups()
    tokens = [x for x in re.split(r'[,，\s]+', content) if x]
    items = {ALIASES.get(x, x.upper()) for x in tokens}
    if not items:
        return current, '상품 이름을 입력해주세요.'
    unknown = items - set(products)
    if unknown:
        return current, (
            '등록되지 않은 상품이 있습니다. ' + ', '.join(sorted(unknown))
            + '\n\n장바구니는 유지했습니다. `목록`으로 상품을 확인해주세요.'
        )
    if action == '삭제':
        current -= items
        reply = '장바구니에서 제외했습니다. '
    else:
        current |= items
        reply = '장바구니에 반영했습니다. '
    reply += ', '.join(sorted(items)) + '\n\n'
    return current, reply + recommendation_text(current, rules, transaction_count)


def reset_conversation():
    st.session_state.basket = set()
    st.session_state.messages = [{'role': 'assistant', 'content': WELCOME}]


def main():
    st.set_page_config(page_title='장바구니 플러스', page_icon='🛒')
    st.title('🛒 장바구니 플러스')
    if not st.session_state.get('authenticated', False):
        with st.form('login', clear_on_submit=True):
            password = st.text_input('접속 비밀번호', type='password')
            submitted = st.form_submit_button('입장하기')
        if submitted:
            if password == 'pnumis':
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error('비밀번호가 올바르지 않습니다.')
        st.stop()

    rules, products, transaction_count = load_rules()
    if 'basket' not in st.session_state:
        reset_conversation()
    st.caption(
        f'구매 기록 {transaction_count}건의 연관규칙으로 추천하는 수업용 앱입니다. '
        '상품명 또는 안내된 명령을 입력해주세요.'
    )
    with st.sidebar:
        st.subheader('현재 장바구니')
        st.write(', '.join(sorted(st.session_state.basket)) or '비어 있습니다.')
        st.button('대화·장바구니 초기화', on_click=reset_conversation)
        if st.button('로그아웃'):
            st.session_state.clear()
            st.rerun()
        with st.expander('상품 이름과 추천 기준'):
            st.write(', '.join(products))
            st.write('한글 입력 가능 상품\n\n' + ', '.join(ALIASES))
            st.caption('COCK는 의미를 확인하지 않아 원본 이름을 유지했습니다. 설탕은 원본 SUGER에 대응합니다.')
            st.write('지지도 10% 이상, 신뢰도 50% 이상, 향상도 1 초과. 최대 3개 추천.')
            st.caption('구매 기록이 작아 수치가 실제 고객의 구매 확률을 보장하지 않습니다.')
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])
    prompt = st.chat_input('예: 빵, 우유 / 추가 버터 / 삭제 우유')
    if prompt:
        basket, reply = respond(
            prompt, st.session_state.basket, rules, products, transaction_count
        )
        st.session_state.basket = basket
        st.session_state.messages.extend([
            {'role': 'user', 'content': prompt},
            {'role': 'assistant', 'content': reply}
        ])
        st.rerun()


if __name__ == '__main__':
    main()
