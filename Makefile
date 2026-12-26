LIB = microtorch/kernels/_build/libmtcpu.so
SRC = microtorch/kernels/cpu.c

$(LIB): $(SRC)
	mkdir -p $(dir $(LIB))
	cc -O3 -Wall -shared -fPIC $(SRC) -o $(LIB) -lm

run: $(LIB)
	uv run main.py

clean:
	rm -rf $(dir $(LIB))
