import os
import re
import time
from typing import Dict, List, Tuple

# from langchain.prompts import PromptTemplate, FewShotPromptTemplate
# from langchain.chains import LLMChain
# from langchain.chat_models import ChatOpenAI, AzureChatOpenAI
from classlike_prompt.feedback_prompt import FEEDBACK_PROMPT

from single_flow.post_process import RewardFunctionConverter


class BasicHumanFeedbackCodeGenerator:
    def __init__(self, info_prompt, model_name: str = "gpt4", **kwargs: Dict) -> None:
        self.info_prompt_template = info_prompt
        if model_name in ["gpt-5", "gpt-3.5-turbo", "gpt-4", "gpt-4-0314", "gpt-5-mini"]: # require update
            self.llm = OpenAIChat(model_name=model_name, **kwargs)
        elif model_name in ["codellama_34b", "llama_2_70b"]:
            self.llm = HuggingFaceLLM(name=model_name, **kwargs)
        elif model_name in ["gemini-2.5-flash"]:
            self.llm = genaiChat(model_name=model_name, **kwargs)
        else:
            raise ValueError(f"Model name {model_name} not supported!")


    def generate_code(self, instruction: str, map_dict: dict, history: dict) -> Tuple[str, str]:
        code_content = ""
        while True:
            examples = [FEEDBACK_PROMPT.format(general_code=history["general_code"], description=history["description"], feedback=history["feedback"])]

            suffix = "Re-imagine which steps is missed or wrong.\nShow me the improved code as below:"

            formatted_prompt = self.info_prompt_template.format(instruction=instruction) + suffix

            response = self.llm.generate(formatted_prompt)

            pattern = r"\```python\n(.+?)\n```" if "```python" in response else r"\```\n(.+?)\n```"
            match = re.search(pattern, response, re.DOTALL)
            if match:
                code_content = match.group(1)
                break
            else:
                print(response)
                time.sleep(5)
                print("No match!")
                continue

        general_code = code_content

        # Post-processing, replace the general terms with specific terms
        converter = RewardFunctionConverter(map_dict)
        specific_code = converter.general_to_specific(general_code)

        return general_code, specific_code
