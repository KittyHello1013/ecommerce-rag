# 知识库构建
import os
import hashlib

def check_md5(md5_str:str):
  # 检查传入的md5是否存在了
  if not os.path.exists("./data/md5.text"):
    # 文件没处理过
    open("./data/md5.text","w",encoding="utf-8").close()
    return False
  else:
    for line in open("./data/md5.text",'r',encoding="utf-8").readlines():
      line = line.strip()
      if line==md5_str:
        return True
    return False

def save_md5(md5_str:str):
  # 存入
  with open("./data/md5.text",'a',encoding="utf-8") as f:
    f.write(md5_str+'\n')


def get_string_md5(input_str:str):
  #将传入的md5转为md5字符串
  str_byte = input_str.encode(encoding="utf-8")

  md5_obj = hashlib.md5()
  # 更新
  md5_up = md5_obj.update(str_byte)
  #转16进制，不管文件多大，所有字符转后都是32位
  return md5_obj.hexdigest()



class KonwledgeBaseService(object):

  def __init__(self):
    self.chroma = None
    self.spliter = None

  def upload_by_str(self,data,filename):
    # 将传入的字符串向量化并存入数据库
    pass

if __name__ =='__main__':
  r1 = get_string_md5("周杰轮")
  r2 = get_string_md5("你好")
  r3 = get_string_md5("我好")
  if not check_md5(r3):
    save_md5(r3)
  print(check_md5(r3))