"""Cumulative observed API usage; estimates and unknown requests stay separate."""
class UsageAudit:
    def __init__(self):
        self.input_tokens=0;self.output_tokens=0;self.api_responses=0
        self.estimated_responses=0;self.missing_usage=0;self.invalid_responses=0
    def record(self,usage,source='unknown'):
        if source!='api':
            self.missing_usage+=1
            if source=='estimate':self.estimated_responses+=1
            return
        if hasattr(usage,'model_dump'):usage=usage.model_dump()
        if not isinstance(usage,dict):self.missing_usage+=1;return
        a=usage.get('prompt_tokens');b=usage.get('completion_tokens')
        if not all(isinstance(v,int) and not isinstance(v,bool) and v>=0 for v in (a,b)):
            self.missing_usage+=1;return
        self.input_tokens+=a;self.output_tokens+=b;self.api_responses+=1
    def snapshot(self):return dict(self.__dict__)
