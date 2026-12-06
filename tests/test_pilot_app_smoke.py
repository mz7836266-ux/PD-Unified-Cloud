from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_unified_home_renders_before_and_after_development_gate():
    app=Path(__file__).resolve().parents[1]/"app"/"unified_app.py"
    test=AppTest.from_file(str(app)).run()
    assert not test.exception
    button=next(b for b in test.button if "确认仅使用开发测试素材" in b.label)
    button.click().run()
    assert not test.exception
    next(field for field in test.text_input if field.key=="subject_id_input").set_value("TEST").run()
    assert not test.exception
    assert any("分析全部语音" in b.label for b in test.button)
