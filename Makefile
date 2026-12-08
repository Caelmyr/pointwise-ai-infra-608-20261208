CC=gcc
libexperts.so: experts.c
	$(CC) -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared experts.c -o libexperts.so
clean:
	rm -f libexperts.so
