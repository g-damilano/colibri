.PHONY: all glm dory dory-check deepseek-v4 portable test check cuda-test clean install uninstall

all glm dory dory-check deepseek-v4 portable test check cuda-test clean install uninstall:
	$(MAKE) -C c $@
