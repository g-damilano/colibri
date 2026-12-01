"""Real socket reads: preserve slow success and real deadlines; bound abort."""
import socket
import threading
import time
import unittest
from gateway import CancellableReadSocket
from lifecycle import RequestCancelled


class CancellableReadTests(unittest.TestCase):
    def pair(self, timeout=2):
        # TCP rather than socketpair: exercise the same Windows socket family.
        listener=socket.socket()
        listener.bind(('127.0.0.1',0)); listener.listen()
        client=socket.create_connection(listener.getsockname(),timeout=timeout)
        peer,_=listener.accept(); listener.close()
        self.addCleanup(peer.close)
        cancelled=threading.Event()
        wrapped=CancellableReadSocket.adopt(client,cancelled)
        self.addCleanup(wrapped.close)
        return wrapped,peer,cancelled

    def test_slow_headers_and_body_survive_polling_intervals(self):
        client,peer,_=self.pair()
        def send():
            time.sleep(.25)
            peer.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n')
            time.sleep(.25); peer.sendall(b'ok')
        worker=threading.Thread(target=send); worker.start()
        try:
            stream=client.makefile('rb')
            self.addCleanup(stream.close)
            self.assertEqual(stream.readline(),b'HTTP/1.1 200 OK\r\n')
            self.assertEqual(stream.readline(),b'Content-Length: 2\r\n')
            self.assertEqual(stream.readline(),b'\r\n')
            self.assertEqual(stream.read(2),b'ok')
            self.assertEqual(client.gettimeout(),2)
        finally: worker.join(2)

    def test_cancel_silent_read_without_cross_thread_shutdown(self):
        client,_,cancelled=self.pair()
        timer=threading.Timer(.2,cancelled.set); timer.start()
        started=time.monotonic()
        try:
            with self.assertRaises(RequestCancelled): client.recv_into(bytearray(8))
            self.assertLess(time.monotonic()-started,1.5)
            self.assertEqual(client.gettimeout(),2)
        finally: timer.join()

    def test_real_read_timeout_not_silently_disabled(self):
        client,_,_=self.pair(timeout=.25)
        started=time.monotonic()
        with self.assertRaises(TimeoutError): client.recv_into(bytearray(8))
        self.assertGreaterEqual(time.monotonic()-started,.2)
        self.assertLess(time.monotonic()-started,1.5)
        self.assertEqual(client.gettimeout(),.25)

    def test_peer_eof_is_preserved(self):
        client,peer,_=self.pair(); peer.shutdown(socket.SHUT_WR)
        self.assertEqual(client.recv_into(bytearray(8)),0)


if __name__=='__main__': unittest.main()
