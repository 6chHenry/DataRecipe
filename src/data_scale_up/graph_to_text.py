"""
Graph to Text Generator

"""
from typing import Dict, List, Optional, Tuple
import json


class GraphToTextGenerator:
    """Causall graph to text generator"""
    
    def __init__(self, model=None, tokenizer=None):

        self.model = model
        self.tokenizer = tokenizer
    
    def set_llm_components(self, model, tokenizer):
        
        self.model = model
        self.tokenizer = tokenizer
    
    def graph_to_task_description(
        self, 
        causal_graph: Dict[str, List[str]], 
        custom_prompt: str = ""
    ) -> str:
        """
        将因果图转换为具体的任务描述
        
        Args:
            causal_graph: 因果图的邻接表表示 {node: [target_nodes]}
            custom_prompt: 自定义提示词
            
        Returns:
            str: 生成的任务描述
        """
        # 1. 提取关键的因果关系对
        key_relations = self._extract_key_relations(causal_graph)
        
        # 2. 构建任务描述的prompt
        task_prompt = self._build_task_prompt(key_relations, custom_prompt)
        
        # 3. 调用LLM生成任务描述
        task_description = self._generate_task_with_llm(task_prompt)
        
        return task_description
    
    def _extract_key_relations(self, causal_graph: Dict[str, List[str]]) -> List[Tuple[str, str]]:
        """提取关键的因果关系对"""
        key_relations = []
        
        for source, targets in causal_graph.items():
            for target in targets:
                # 解析节点名称：category.type.value
                source_parts = source.split('.')
                target_parts = target.split('.')
                
                if len(source_parts) >= 3 and len(target_parts) >= 3:
                    source_category = source_parts[0]
                    source_type = source_parts[1]  # attr/aff
                    source_value = '.'.join(source_parts[2:])
                    
                    target_category = target_parts[0]
                    target_type = target_parts[1]  # attr/aff
                    target_value = '.'.join(target_parts[2:])
                    
                    # 构建关系描述
                    relation_desc = {
                        'source': {
                            'category': source_category,
                            'type': source_type,
                            'value': source_value,
                            'full_name': source
                        },
                        'target': {
                            'category': target_category,
                            'type': target_type,
                            'value': target_value,
                            'full_name': target
                        }
                    }
                    
                    key_relations.append(relation_desc)
        
        return key_relations
    
    def _build_task_prompt(self, key_relations: List[Dict], custom_prompt: str) -> str:
        """构建任务描述生成的prompt"""
        prompt_parts = [
            "你是一个智能任务描述生成器。根据给定的因果关系，生成简洁明确的任务描述。",
            "",
            "节点命名规则：",
            "- category.attr.value: 表示物体的属性",
            "- category.aff.value: 表示物体的功能或动作",
            "",
            "任务：根据以下因果关系生成具体的任务描述。"
        ]
        
        if key_relations:
            prompt_parts.append("")
            prompt_parts.append("因果关系：")
            
            for i, relation in enumerate(key_relations, 1):
                source = relation['source']
                target = relation['target']
                
                prompt_parts.append(f"{i}. {source['full_name']} → {target['full_name']}")
                
                # 添加更详细的解释
                if source['type'] == 'attr':
                    source_desc = f"{source['category']}的{source['value']}属性"
                else:
                    source_desc = f"{source['category']}的{source['value']}功能"
                
                if target['type'] == 'attr':
                    target_desc = f"{target['category']}的{target['value']}属性"
                else:
                    target_desc = f"{target['category']}的{target['value']}功能"
                
                prompt_parts.append(f"   解释：{source_desc} 影响 {target_desc}")
        
        prompt_parts.extend([
            "",
            "要求：",
            "1. 生成简洁的任务描述（1-5个词）",
            "2. 任务描述要体现核心动作或目标",
            "3. 优先考虑功能节点(aff)表示的动作",
            "4. 如果涉及多个关系，生成综合性的任务描述",
            ""
        ])
        
        # 添加示例
        prompt_parts.extend([
            "示例：",
            "- apple.attr.fresh → apple.aff.eat  =>  任务：吃苹果",
            "- cup.attr.empty → cup.aff.fill  =>  任务：装水",
            "- door.attr.closed → door.aff.open  =>  任务：开门",
            ""
        ])
        
        if custom_prompt:
            prompt_parts.extend([
                "特殊要求：",
                custom_prompt,
                ""
            ])
        
        prompt_parts.extend([
            "请根据以上因果关系生成任务描述：",
            "任务："
        ])
        
        return "\n".join(prompt_parts)
    
    def _generate_task_with_llm(self, prompt: str) -> str:
        """使用LLM生成任务描述"""
        # TODO: 实现LLM调用逻辑
        try:
            # 这里是LLM调用的占位符
            # 实际实现时需要根据具体的模型接口进行调用
            
            # 示例伪代码：
            # inputs = self.tokenizer(prompt, return_tensors="pt")
            # outputs = self.model.generate(**inputs, max_length=50, temperature=0.3)
            # response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # task = response[len(prompt):].strip()
            # return task
            
            # 临时的基于规则的后备方案
            return self._generate_task_fallback(prompt)
            
        except Exception as e:
            print(f"LLM生成任务描述失败: {e}")
            return self._generate_task_fallback(prompt)
    
    def _generate_task_fallback(self, prompt: str) -> str:
        """后备的任务描述生成（基于规则）"""
        # 从prompt中提取关系信息进行简单的规则匹配
        lines = prompt.split('\n')
        
        for line in lines:
            if '→' in line and '.' in line:
                # 提取第一个因果关系
                parts = line.split('→')
                if len(parts) == 2:
                    source = parts[0].strip()
                    target = parts[1].strip()
                    
                    # 解析节点
                    if '.' in source and '.' in target:
                        source_parts = source.split('.')
                        target_parts = target.split('.')
                        
                        if len(source_parts) >= 3 and len(target_parts) >= 3:
                            source_category = source_parts[0]
                            target_category = target_parts[0] 
                            target_type = target_parts[1]
                            target_value = '.'.join(target_parts[2:])
                            
                            # 基于目标功能生成任务
                            if target_type == 'aff':
                                if target_value == 'eat':
                                    return f"吃{source_category}"
                                elif target_value == 'drink':
                                    return f"喝{source_category}"
                                elif target_value == 'open':
                                    return f"打开{target_category}"
                                elif target_value == 'close':
                                    return f"关闭{target_category}"
                                elif target_value == 'fill':
                                    return f"装{target_category}"
                                elif target_value == 'empty':
                                    return f"清空{target_category}"
                                elif target_value == 'move':
                                    return f"移动{target_category}"
                                elif target_value == 'grab' or target_value == 'grasp':
                                    return f"抓取{target_category}"
                                elif target_value == 'place':
                                    return f"放置{target_category}"
                                else:
                                    return f"{target_value}{target_category}"
                            else:
                                # 如果目标是属性，基于源功能生成
                                source_type = source_parts[1]
                                source_value = '.'.join(source_parts[2:])
                                if source_type == 'aff':
                                    return f"{source_value}{source_category}"
                
                break
        
        return "执行任务"  # 默认任务描述
    
    def graph_to_text(
        self, 
        causal_graph: Dict[str, List[str]], 
        custom_prompt: str = "", 
        output_style: str = "natural"
    ) -> str:
        """
        将因果图转换为详细的文字描述
        
        Args:
            causal_graph: 因果图的邻接表表示 {node: [target_nodes]}
            custom_prompt: 自定义提示词
            output_style: 输出风格 ("natural", "formal", "academic")
            
        Returns:
            str: 生成的文字描述
        """
        # 1. 将图结构转换为文本表示
        graph_text = self._graph_to_structured_text(causal_graph)
        
        # 2. 构建完整的prompt
        full_prompt = self._build_prompt(graph_text, custom_prompt, output_style)
        
        # 3. 调用LLM生成描述
        description = self._generate_with_llm(full_prompt)
        
        return description
    
    def _graph_to_structured_text(self, causal_graph: Dict[str, List[str]]) -> str:
        """graph structure to structured text"""
        lines = []
        
        total_nodes = len(causal_graph)
        total_edges = sum(len(targets) for targets in causal_graph.values())
        
        lines.append(f"因果图统计信息：")
        lines.append(f"- 节点数量: {total_nodes}")
        lines.append(f"- 边数量: {total_edges}")
        lines.append("")
        
        all_nodes = set(causal_graph.keys())
        for targets in causal_graph.values():
            all_nodes.update(targets)
        
        lines.append("图中包含的节点：")
        for node in sorted(all_nodes):
            lines.append(f"- {node}")
        lines.append("")
        
        lines.append("因果关系：")
        causal_relations = []
        for source, targets in causal_graph.items():
            if targets:  
                for target in targets:
                    causal_relations.append(f"{source} → {target}")
        
        if causal_relations:
            for relation in sorted(causal_relations):
                lines.append(f"- {relation}")
        else:
            lines.append("- 没有检测到因果关系")
        
        return "\n".join(lines)
    
    def _build_prompt(self, graph_text: str, custom_prompt: str, output_style: str) -> str:
        """构建完整的prompt"""
        style_instructions = {
            "natural": "请用自然、易懂的语言描述这个因果图，就像在向朋友解释一样。",
            "formal": "请用正式、准确的语言描述这个因果图的结构和关系。",
            "academic": "请用学术性的语言分析这个因果图，包括其结构特征和因果关系的含义。"
        }
        
        style_instruction = style_instructions.get(output_style, style_instructions["natural"])
        
        prompt_parts = [
            "以下是一个因果图的结构化描述：",
            "",
            graph_text,
            "",
            style_instruction
        ]
        
        if custom_prompt:
            prompt_parts.extend([
                "",
                "附加要求：",
                custom_prompt
            ])
        
        prompt_parts.extend([
            "",
            "请基于以上信息生成一段完整的文字描述："
        ])
        
        return "\n".join(prompt_parts)
    
    def _generate_with_llm(self, prompt: str) -> str:
        """使用LLM生成描述"""
        # TODO: 实现LLM调用逻辑
        try:
            # 这里是LLM调用的占位符
            # 实际实现时需要根据具体的模型接口进行调用
            
            # 示例伪代码：
            # inputs = self.tokenizer(prompt, return_tensors="pt")
            # outputs = self.model.generate(**inputs, max_length=512, temperature=0.7)
            # response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # return response[len(prompt):].strip()
            
            return f"[LLM生成描述] 基于提供的因果图结构，这里应该是LLM生成的自然语言描述。\n\nPrompt:\n{prompt}"
            
        except Exception as e:
            print(f"LLM生成失败: {e}")
            return f"LLM生成失败，错误信息: {str(e)}"
    
    
    def batch_generate(
        self, 
        graph_list: List[Dict[str, List[str]]], 
        prompts: List[str] = None,
        output_style: str = "natural"
    ) -> List[str]:
        """
        批量生成描述
        
        Args:
            graph_list: 因果图列表
            prompts: 对应的提示词列表 (可选)
            output_style: 输出风格
            
        Returns:
            List[str]: 生成的描述列表
        """
        if prompts is None:
            prompts = [""] * len(graph_list)
        elif len(prompts) != len(graph_list):
            raise ValueError("prompts列表长度必须与graph_list相同")
        
        results = []
        for graph, prompt in zip(graph_list, prompts):
            description = self.graph_to_text(graph, prompt, output_style)
            results.append(description)
        
        return results
    
    def export_analysis(
        self, 
        causal_graph: Dict[str, List[str]], 
        description: str,
        output_path: str = None
    ) -> Dict:
        """
        导出完整的分析结果
        
        Args:
            causal_graph: 原始因果图
            description: 生成的描述
            output_path: 输出文件路径 (可选)
            
        Returns:
            Dict: 包含图结构和描述的完整结果
        """
        # 计算图的统计信息
        all_nodes = set(causal_graph.keys())
        for targets in causal_graph.values():
            all_nodes.update(targets)
        
        total_edges = sum(len(targets) for targets in causal_graph.values())
        
        # 构建结果
        result = {
            "causal_graph": causal_graph,
            "description": description,
            "statistics": {
                "node_count": len(all_nodes),
                "edge_count": total_edges,
                "nodes": list(sorted(all_nodes))
            },
            "timestamp": None  # 可以添加时间戳
        }
        
        # 如果指定了输出路径，保存到文件
        if output_path:
            try:
                import json
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"分析结果已保存到: {output_path}")
            except Exception as e:
                print(f"保存文件失败: {e}")
        
        return result


def create_generator_with_llm(model_path: str = None) -> GraphToTextGenerator:
    """
    创建带有LLM的生成器
    
    Args:
        model_path: 模型路径
        
    Returns:
        GraphToTextGenerator: 配置好的生成器实例
    """
    generator = GraphToTextGenerator()
    
    if model_path:
        try:
            from src.llm.llm_loader import load_model_and_tokenizer
            model, tokenizer = load_model_and_tokenizer(model_path)
            generator.set_llm_components(model, tokenizer)
            print(f"成功加载模型: {model_path}")
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("将使用后备描述生成器")
    
    return generator
