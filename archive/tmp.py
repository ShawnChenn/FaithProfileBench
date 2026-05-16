import json

def find_user_position(user_id_to_find, file_path):
    """
    查找指定用户ID在JSON文件中的位置
    返回：(用户索引, 行号, 是否找到)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for index, user_data in enumerate(data):
            if user_data.get('user_id') == user_id_to_find:
                # 估算行号：每个用户大约占用4行（包括缩进和格式）
                estimated_line = index * 4 + 2  # +2 是因为文件开头的 [
                return index, estimated_line, True
        
        return -1, -1, False
    
    except Exception as e:
        print(f"Error: {e}")
        return -1, -1, False

def find_user_in_processing_order(user_id_to_find):
    """
    模拟API处理顺序，查找用户ID的处理位置
    """
    # 这里需要amazon_k_best_features.json文件
    # 由于文件不存在，我们用现有的profiles文件来模拟
    
    file_path = "./user_profiles/amazon_profiles_mistral.json"
    index, line_num, found = find_user_position(user_id_to_find, file_path)
    
    if found:
        print(f"✅ 找到用户 {user_id_to_find}:")
        print(f"   - 用户索引: {index + 1} (第{index + 1}个用户)")
        print(f"   - 估算行号: {line_num}")
        print(f"   - 处理进度: {((index + 1) / get_total_users(file_path)) * 100:.2f}%")
        return index + 1
    else:
        print(f"❌ 未找到用户 {user_id_to_find}")
        return -1

def get_total_users(file_path):
    """获取总用户数"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return len(data)
    except:
        return 0

# 使用示例
if __name__ == "__main__":
    # 查找特定用户ID
    target_user_id = "A1KAS2W1TD8UOU"  # 您提到的用户ID
    
    print(f"正在查找用户ID: {target_user_id}")
    print("=" * 50)
    
    position = find_user_in_processing_order(target_user_id)
    
    # 获取总用户数
    total_users = get_total_users("./user_profiles/amazon_profiles_mistral.json")
    print(f"\n📊 统计信息:")
    print(f"   - 总用户数: {total_users}")
    
    if position > 0:
        print(f"   - 剩余用户: {total_users - position}")
        print(f"   - 已处理: {position}/{total_users}")

