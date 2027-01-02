import streamlit as st

st.title("知识库更新服务")

# 上传文件入口
up_load_file = st.file_uploader(
  label="请上传文件",
  type=['txt'],
  accept_multiple_files=False,
)
# 判断文件不是空的就输出信息
if up_load_file is not None:
  file_name = up_load_file.name,
  file_type = up_load_file.type,
  file_size = up_load_file.size /1024

  st.subheader(f"文件名：{file_name}")
  st.write(f"格式：{file_type},大小：{file_size:.2f}KB")

  text = up_load_file.getvalue().decode(encoding="utf-8")
  st.write(text)