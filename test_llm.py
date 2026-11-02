from core.api_client import health_check, ask_llm, get_status, clear_cache

# print('health',health_check())
# print('Status',get_status())
# clear_cache()
# print('EN:', ask_llm("my name is Tanish","english"))
# print('HI:', ask_llm('Aap kaun hain?', lang='hindi'))
# print('MR:', ask_llm('Tu kaye kaye karu shaktes?', lang='marathi'))


while True:
    q = input("Type:")
    
    if q == "q":
        break
    else:
        ans = ask_llm(q,lang="english")

    print(ans)


