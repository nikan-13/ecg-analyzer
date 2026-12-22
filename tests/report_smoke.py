from streamlit.testing.v1 import AppTest

at = AppTest.from_file("../app/streamlit_app.py", default_timeout=70).run()
assert not at.exception, at.exception
at.switch_page("pages/1_Report.py").run()
assert not at.exception, at.exception
for s in at.sidebar.radio[0].options:
    at.sidebar.radio[0].set_value(s).run()
    print(s, len(at.get("plotly_chart")), flush=True)
    assert not at.exception, at.exception

    if s == "Кластеризация":
        for mode in ("Ward", "GMM"):
            at.main.radio[0].set_value(mode).run()
            assert not at.exception, at.exception
    if s == "Разбор модели":
        for key in ("Forest", "Perceptron", "MLP"):
            at.main.selectbox[0].set_value(key).run()
            assert not at.exception, at.exception
    if s == "Сравнение":
        at.main.selectbox[0].set_value("CD").run()
        at.main.slider[0].set_value(29).run()
        assert not at.exception, at.exception
