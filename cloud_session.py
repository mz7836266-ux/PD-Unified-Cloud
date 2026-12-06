"""Temporary session-local storage for the cloud demonstration, not clinical data."""
from pathlib import Path
from tempfile import TemporaryDirectory


def session_root(state):
    key = "_pd_cloud_tempdir"
    if key not in state:
        state[key] = TemporaryDirectory(prefix="pd-unified-demo-")
    return Path(state[key].name)


def cloud_gate(st):
    st.warning("云端开发测试版：文件会上传到远程服务器处理。仅允许合成数据或不含患者信息的授权开发测试素材；禁止上传真实患者视频、录音、病历和身份信息。")
    if not st.session_state.get("_pd_cloud_ack"):
        if st.button("确认仅使用开发测试素材，进入程序", key="_pd_cloud_accept"):
            st.session_state["_pd_cloud_ack"] = True
            st.rerun()
        st.stop()
    root = session_root(st.session_state)
    with st.sidebar:
        st.caption("当前会话使用独立临时目录；刷新/断线/重启可能丢失结果，请及时导出。")
        if st.button("清空本次云端测试数据", key="_pd_cloud_clear"):
            st.session_state["_pd_cloud_tempdir"].cleanup()
            st.session_state.clear()
            st.rerun()
    return root
