import sys
import os

# 方法1：推荐方式 - 使用项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)  # 关键！

# 现在可以使用包导入
try:
    from data import DataProcess
    print("✓ 成功导入: from data import DataProcess")
    
    # 使用模块中的内容
    # 例如：DataProcess.some_function()
    
except ImportError:
    print("包导入失败，尝试直接导入...")
    
    # 方法2：直接导入
    sys.path.insert(0, os.path.join(project_root, 'data'))
    import DataProcess
    print("✓ 成功导入: import DataProcess")

# 显示可用内容
print("\n可用内容:")
for attr in dir(DataProcess):
    if not attr.startswith('__'):
        print(f"  {attr}")

# 使用示例
# 假设DataProcess中有process_data函数
if hasattr(DataProcess, 'process_data'):
    DataProcess.process_data()
else:
    print("注意：没有找到process_data函数")


# 方法3：相对导入（仅在包内使用）
print("=" * 60)
print("DIAGNOSTIC REPORT")
print("=" * 60)

# 1. 基本信息
print("\n1. 基本信息:")
print(f"   当前文件: {__file__}")
print(f"   绝对路径: {os.path.abspath(__file__)}")
print(f"   当前工作目录: {os.getcwd()}")
print(f"   Python版本: {sys.version}")

# 2. 项目结构
print("\n2. 项目结构:")
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(f"   项目根目录: {project_root}")

data_dir = os.path.join(project_root, 'data')
print(f"   data目录: {data_dir}")
print(f"   data目录存在? {os.path.exists(data_dir)}")

# 3. 列出data目录内容
print("\n3. data目录内容:")
if os.path.exists(data_dir):
    for item in os.listdir(data_dir):
        item_path = os.path.join(data_dir, item)
        print(f"   {item} - 文件? {os.path.isfile(item_path)}, 大小: {os.path.getsize(item_path) if os.path.isfile(item_path) else 'N/A'} bytes")
else:
    print("   data目录不存在!")

# 4. 检查文件实际名称（大小写敏感）
print("\n4. 检查DataProcess相关文件:")
data_process_files = []
if os.path.exists(data_dir):
    for f in os.listdir(data_dir):
        if 'data' in f.lower() and 'process' in f.lower():
            data_process_files.append(f)
            print(f"   找到相关文件: {f}")

# 5. Python路径
print("\n5. Python搜索路径 (sys.path):")
for i, path in enumerate(sys.path):
    if i < 10:  # 只显示前10个
        print(f"   [{i}] {path}")
    elif i == 10:
        print(f"   ... 还有 {len(sys.path)-10} 个路径")

# 6. 测试各种导入方式
print("\n6. 测试导入:")
data_process_path = None

if data_process_files:
    # 假设第一个是我们要的文件
    actual_filename = data_process_files[0]
    data_process_path = os.path.join(data_dir, actual_filename)
    
    print(f"   尝试导入: {actual_filename}")
    
    # 方法A: 直接添加data目录
    sys.path.insert(0, data_dir)
    print(f"   已添加路径: {data_dir}")
    
    module_name = os.path.splitext(actual_filename)[0]
    print(f"   模块名应为: {module_name}")
    
    # 测试导入
    tests = [
        (f"import {module_name}", f"import {module_name}"),
        (f"from {module_name} import *", f"from {module_name} import *"),
    ]
    
    for test_name, import_stmt in tests:
        print(f"\n   尝试: {test_name}")
        try:
            exec(import_stmt)
            print(f"   ✓ 成功")
        except Exception as e:
            print(f"   ✗ 失败: {type(e).__name__}: {e}")
            if "ModuleNotFoundError" in str(type(e)):
                print(f"     详细: 找不到模块 '{module_name}'")
    
    # 检查模块是否有语法错误
    print(f"\n   检查文件语法:")
    try:
        with open(data_process_path, 'r', encoding='utf-8') as f:
            content = f.read()
        compile(content, data_process_path, 'exec')
        print(f"   ✓ 语法检查通过")
    except SyntaxError as e:
        print(f"   ✗ 语法错误: {e}")
        print(f"     位置: 第{e.lineno}行, 列{e.offset}")
    
    # 测试直接导入
    print(f"\n   测试直接导入:")
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(module_name, data_process_path)
        if spec is None:
            print(f"   ✗ spec_from_file_location返回None")
        else:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            print(f"   ✓ importlib导入成功")
            print(f"     模块属性: {dir(module)}")
    except Exception as e:
        print(f"   ✗ importlib失败: {type(e).__name__}: {e}")
        traceback.print_exc()

print("\n" + "=" * 60)
print("诊断结束")
print("=" * 60)    