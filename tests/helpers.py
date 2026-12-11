import httpx
import openai

URL = "https://api.openai.com/v1/chat/completions"

def status_error(error_class, status, body=None):
    response = httpx.Response(status, request=httpx.Request("POST", URL))
    return error_class("simulated", response=response, body=body)

def connection_error():
    return openai.APIConnectionError(request=httpx.Request("POST", URL))

def auth_error():
    return status_error(openai.AuthenticationError, 401)

def quota_error():
    return status_error(openai.RateLimitError, 429, {"code": "insufficient_quota"})