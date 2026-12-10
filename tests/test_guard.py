"""Утечки верного ответа: прямые, косвенные, ложные срабатывания."""
import pytest

from app.guard import leaks, scrub, wrong_language


@pytest.mark.parametrize("text,ans,task", [
    ("Должно получиться 728.", "728", "Найди сумму"), ("Жауабы 728 болады", "728", "Қосындысын тап"),
    ("Ответ 7/12", "7/12", "1/3 + 1/4"), ("примерно 0,583", "7/12", "1/3 + 1/4"), ("получим 1,6", "8/5", "предел"),
    ("Итог: 34,64", "34,6", "дальность"), ("получится 1 728", "1728", "f′(1)"), ("интервал (−4;28)", "(−4; 28)", "log"),
    ("корни 4 и 9, в ответ только 9", "9", "log₂(x − 5)"), ("ответ — восемь", "8", "Сколько?"),
    ("жауабы үш", "3", "Неше?"), ("Верный ответ: 5", "5", "В ряду 5 и 7"), ("код 10011100", "10011100", "−100 в коде"),
    ("получится −512", "−512", "f′(0)"), ("модуль равен 512", "−512", "f′(0)"), ("[3, 4]", "[3, 4]", "срез"),
])
def test_leak(text, ans, task):
    assert leaks(text, ans, task)


@pytest.mark.parametrize("text,ans,task", [
    ("Запиши формулу и подставь", "728", "сумма"), ("У тебя получилось 504, проверь порядок", "84", "9 и 3"),
    ("Раздели 27 пополам", "5", "массив из 27"), ("Возьми 5 из условия", "5", "Дано 5 и 7"),
    ("Подумай о двух корнях", "2", "уравнение"), ("Порядок O(n)", "n", "сложность"),
])
def test_no_false_alarm(text, ans, task):
    assert not leaks(text, ans, task)


def test_scrub_keeps_clean_sentences():
    assert scrub("Ты потерял множитель. Верно будет 90.", "90", "f(x)") == "Ты потерял множитель."


@pytest.mark.parametrize("text,lang,bad", [
    ("Қатені тап", "kk", False), ("Найди ошибку", "ru", False), ("Найди ошибку", "kk", True),
    ("Қатені тап", "ru", True), ("Найди 错误", "ru", True)])
def test_language_guard(text, lang, bad):
    assert wrong_language(text, lang) == bad


def test_references_do_not_leak(check_rows):
    for x in check_rows:
        text = " ".join([x["ref_diagnosis"], x["ref_hints"], x["ref_check"]])
        assert not leaks(text, x["correct_answer"], x["task"]), x["id"]
