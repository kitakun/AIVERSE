// Outgoing WebSocket connections over WinHTTP (hook 33): system TLS and proxy settings, so a Windows game reaches a wss:// server.
// WinHTTP blocks, so each connection has two threads of its own: one connects and reads, one writes. They own the shared state together
// with the Conn and end by themselves; the Conn never waits for them.
#include "engine/net/WebSocket.h"
#include <windows.h>
#include <winhttp.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace aiverse::net {
namespace {
struct Handle {
    HINTERNET h=nullptr;
    ~Handle(){close();}
    void close(){if(h)WinHttpCloseHandle(h);h=nullptr;}
};
struct Outgoing { Bytes data;bool latest=false; };
struct Shared {
    std::mutex mutex;std::condition_variable wake;
    std::deque<Bytes> in;std::deque<Outgoing> out;
    std::atomic<ConnState> state{ConnState::Connecting};
    bool closing=false;
};

void writeLoop(std::shared_ptr<Shared> s,HINTERNET socket) {
    for(;;){
        Outgoing next;
        {
            std::unique_lock lock(s->mutex);
            s->wake.wait(lock,[&]{return s->closing||!s->out.empty()||s->state==ConnState::Closed;});
            if(s->state==ConnState::Closed)return;
            if(s->out.empty())break;   // closing, everything is sent
            next=std::move(s->out.front());s->out.pop_front();
        }
        if(WinHttpWebSocketSend(socket,WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE,next.data.data(),DWORD(next.data.size()))!=NO_ERROR)break;
    }
    WinHttpWebSocketShutdown(socket,WINHTTP_WEB_SOCKET_SUCCESS_CLOSE_STATUS,nullptr,0);   // the reader sees the answer and ends
}

void readLoop(std::shared_ptr<Shared> s,std::wstring host,std::wstring path,uint16_t port,bool tls) {
    struct Ended {
        std::shared_ptr<Shared> s;
        ~Ended(){{std::lock_guard lock(s->mutex);s->state=ConnState::Closed;}s->wake.notify_all();}
    } ended{s};
    Handle session,connection,request,socket;
    session.h=WinHttpOpen(L"AIVERSE/1",WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,WINHTTP_NO_PROXY_NAME,WINHTTP_NO_PROXY_BYPASS,0);
    if(!session.h)return;
    WinHttpSetTimeouts(session.h,10000,10000,10000,10000);
    connection.h=WinHttpConnect(session.h,host.c_str(),port,0);
    if(connection.h)request.h=WinHttpOpenRequest(connection.h,L"GET",path.c_str(),nullptr,WINHTTP_NO_REFERER,WINHTTP_DEFAULT_ACCEPT_TYPES,tls?WINHTTP_FLAG_SECURE:0);
    if(!request.h||!WinHttpSetOption(request.h,WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET,nullptr,0)||
       !WinHttpSendRequest(request.h,WINHTTP_NO_ADDITIONAL_HEADERS,0,WINHTTP_NO_REQUEST_DATA,0,0,0)||!WinHttpReceiveResponse(request.h,nullptr))return;
    socket.h=WinHttpWebSocketCompleteUpgrade(request.h,0);
    if(!socket.h)return;
    request.close();
    DWORD forever=0;   // silence is normal; WinHTTP's keepalive notices a dead connection
    WinHttpSetOption(socket.h,WINHTTP_OPTION_RECEIVE_TIMEOUT,&forever,sizeof forever);
    {std::lock_guard lock(s->mutex);if(s->closing)return;s->state=ConnState::Connected;}
    std::thread writer(writeLoop,s,socket.h);
    std::vector<uint8_t> buffer(64*1024);Bytes message;
    for(;;){
        DWORD got=0;WINHTTP_WEB_SOCKET_BUFFER_TYPE type{};
        if(WinHttpWebSocketReceive(socket.h,buffer.data(),DWORD(buffer.size()),&got,&type)!=NO_ERROR||type==WINHTTP_WEB_SOCKET_CLOSE_BUFFER_TYPE)break;
        if(message.size()+got>kMaxMessageSize)break;
        message.insert(message.end(),buffer.begin(),buffer.begin()+got);
        if(type==WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE){std::lock_guard lock(s->mutex);s->in.push_back(std::move(message));message={};}
        else if(type==WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE)message.clear();   // the protocol is binary
    }
    {std::lock_guard lock(s->mutex);s->state=ConnState::Closed;}
    s->wake.notify_all();
    writer.join();   // it uses the handle that closes now
}

class WinHttpConn final:public Conn {
public:
    WinHttpConn(std::string url,std::wstring host,std::wstring path,uint16_t port,bool tls):url_(std::move(url)) {
        std::thread(readLoop,s_,std::move(host),std::move(path),port,tls).detach();
    }
    ~WinHttpConn() override {close();}
    void send(const Bytes& m) override {push(m,false);}
    // An older snapshot that still waits is worthless once there is a newer one.
    void sendLatest(const Bytes& m) override {push(m,true);}
    bool recv(Bytes& m) override {
        std::lock_guard lock(s_->mutex);if(s_->in.empty())return false;
        m=std::move(s_->in.front());s_->in.pop_front();return true;
    }
    void update(uint64_t) override {}
    ConnState state() const override {return s_->state;}
    void close() override {{std::lock_guard lock(s_->mutex);s_->closing=true;}s_->wake.notify_all();}
    std::string describe() const override {return url_;}
private:
    void push(const Bytes& m,bool latest) {
        if(m.size()>kMaxMessageSize)return;
        {
            std::lock_guard lock(s_->mutex);if(s_->closing||s_->state==ConnState::Closed)return;
            if(latest)std::erase_if(s_->out,[](const Outgoing& o){return o.latest;});
            s_->out.push_back({m,latest});
        }
        s_->wake.notify_all();
    }
    std::string url_;std::shared_ptr<Shared> s_=std::make_shared<Shared>();
};
}

std::unique_ptr<Conn> connectSecureWebSocket(const std::string& url) {
    const std::string plain="http"+url.substr(2);   // ws -> http, wss -> https
    const int n=MultiByteToWideChar(CP_UTF8,0,plain.c_str(),int(plain.size()),nullptr,0);
    std::wstring wide(size_t(n),L'\0');MultiByteToWideChar(CP_UTF8,0,plain.c_str(),int(plain.size()),wide.data(),n);
    URL_COMPONENTS parts{};parts.dwStructSize=sizeof parts;
    wchar_t host[256],path[2048];
    parts.lpszHostName=host;parts.dwHostNameLength=256;parts.lpszUrlPath=path;parts.dwUrlPathLength=2048;
    if(!WinHttpCrackUrl(wide.c_str(),0,0,&parts)||parts.dwHostNameLength==0)return nullptr;
    std::wstring target(path,parts.dwUrlPathLength);if(target.empty())target=L"/";
    return std::make_unique<WinHttpConn>(url,std::wstring(host,parts.dwHostNameLength),target,parts.nPort,parts.nScheme==INTERNET_SCHEME_HTTPS);
}
} // namespace aiverse::net
