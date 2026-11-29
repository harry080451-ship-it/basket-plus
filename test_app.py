from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest
from app import load_rules, recommend, respond

APP = str(Path(__file__).with_name('app.py'))


class RecommendationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules, cls.products, cls.count = load_rules()

    def answer(self, message, basket=None):
        return respond(message, basket or set(), self.rules, self.products, self.count)

    def test_data(self):
        self.assertEqual(self.count, 20)
        self.assertEqual(len(self.products), 11)

    def test_bread_milk(self):
        result = recommend({'BREAD', 'MILK'}, self.rules)
        self.assertEqual(list(result['추천상품']), ['BUTTER', 'BISCUIT'])
        self.assertAlmostEqual(result.iloc[0]['lift'], 5 / 3)

    def test_add_and_remove(self):
        basket, _ = self.answer('빵, 우유')
        basket, _ = self.answer('추가 버터', basket)
        self.assertEqual(list(recommend(basket, self.rules)['추천상품']), ['JAM', 'TEA', 'BISCUIT'])
        basket, _ = self.answer('삭제 우유', basket)
        self.assertEqual(basket, {'BREAD', 'BUTTER'})

    def test_unknown_atomic(self):
        original = {'MILK'}
        basket, reply = self.answer('빵, 바나나', original)
        self.assertEqual(basket, original)
        self.assertEqual(original, {'MILK'})
        self.assertIn('등록되지 않은', reply)

    def test_case_and_duplicates(self):
        basket, _ = self.answer('bread, milk, BREAD')
        self.assertEqual(basket, {'BREAD', 'MILK'})

    def test_no_matches(self):
        self.assertTrue(recommend(set(), self.rules).empty)
        self.assertTrue(recommend(set(self.products), self.rules).empty)
        self.assertTrue(recommend({'BREAD'}, self.rules).empty)

    def test_no_owned_or_duplicate_recommendations(self):
        basket = {'BREAD', 'MILK', 'BUTTER'}
        result = recommend(basket, self.rules)
        self.assertTrue(result['추천상품'].is_unique)
        self.assertTrue(set(result['추천상품']).isdisjoint(basket))

    def test_reset_and_list(self):
        basket, _ = self.answer('초기화', {'BREAD'})
        self.assertEqual(basket, set())
        basket, reply = self.answer('목록', {'MILK'})
        self.assertEqual(basket, {'MILK'})
        self.assertIn('COCK', reply)


class ScreenTests(unittest.TestCase):
    def login(self):
        app = AppTest.from_file(APP, default_timeout=20).run()
        app.text_input[0].set_value('pnumis')
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_password_gate(self):
        app = AppTest.from_file(APP, default_timeout=20).run()
        self.assertEqual(len(app.chat_input), 0)
        app.text_input[0].set_value('wrong')
        app.button[0].click().run()
        self.assertEqual(len(app.error), 1)
        self.assertEqual(len(app.chat_input), 0)

    def test_chat_and_reset(self):
        app = self.login()
        app.chat_input[0].set_value('빵, 우유').run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state['basket'], {'BREAD', 'MILK'})
        self.assertIn('BUTTER', app.session_state['messages'][-1]['content'])
        app.chat_input[0].set_value('추가 버터').run()
        self.assertIn('JAM', app.session_state['messages'][-1]['content'])
        app.sidebar.button[0].click().run()
        self.assertEqual(app.session_state['basket'], set())
        self.assertEqual(len(app.session_state['messages']), 1)

    def test_session_isolation_and_logout(self):
        first = self.login()
        first.chat_input[0].set_value('우유').run()
        second = self.login()
        self.assertEqual(second.session_state['basket'], set())
        first.sidebar.button[1].click().run()
        self.assertEqual(len(first.chat_input), 0)
        self.assertEqual(len(first.text_input), 1)
        self.assertEqual(len(first.exception), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
