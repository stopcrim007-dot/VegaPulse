#pragma once

#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <functional>
#include <sstream>
#include <iostream>
#include <map>

namespace glimmer {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;

    std::string get_header(const std::string& name) const {
        for (const auto& [k, v] : headers) {
            if (strcasecmp(k.c_str(), name.c_str()) == 0) return v;
        }
        return "";
    }
};

struct HttpResponse {
    int status = 200;
    std::string status_text = "OK";
    std::string content_type = "application/json";
    std::string body;
    std::vector<std::pair<std::string, std::string>> extra_headers;

    std::string to_string() const {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << status_text << "\r\n";
        oss << "Content-Type: " << content_type << "\r\n";
        oss << "Content-Length: " << body.size() << "\r\n";
        oss << "Access-Control-Allow-Origin: *\r\n";
        oss << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
        oss << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
        oss << "Connection: close\r\n";
        for (const auto& [k, v] : extra_headers) {
            oss << k << ": " << v << "\r\n";
        }
        oss << "\r\n";
        oss << body;
        return oss.str();
    }
};

class HttpServer {
public:
    using Handler = std::function<HttpResponse(const HttpRequest&)>;
    using StreamHandler = std::function<bool(const HttpRequest&, int client_fd)>;

    void route(const std::string& method, const std::string& path, Handler h) {
        routes[{method, path}] = h;
    }

    void route_stream(const std::string& method, const std::string& path, StreamHandler h) {
        stream_routes[{method, path}] = h;
    }

    static bool send_all(int fd, const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
            ssize_t r = send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
            if (r <= 0) return false;
            sent += static_cast<size_t>(r);
        }
        return true;
    }

    static void begin_sse(int fd) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        send_all(fd, hdr);
    }

    static bool send_sse_chunk(int fd, const std::string& json_payload) {
        return send_all(fd, "data: " + json_payload + "\n\n");
    }

    void start(int port) {
        int server_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd < 0) { perror("socket"); exit(1); }

        int opt = 1;
        setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(port);

        if (bind(server_fd, (sockaddr*)&addr, sizeof(addr)) < 0) { perror("bind"); exit(1); }
        if (listen(server_fd, 16) < 0) { perror("listen"); exit(1); }

        printf("[server] OpenAI-compatible HTTP/SSE server listening on 0.0.0.0:%d\n", port);

        while (true) {
            sockaddr_in client_addr{};
            socklen_t client_len = sizeof(client_addr);
            int client_fd = accept(server_fd, (sockaddr*)&client_addr, &client_len);
            if (client_fd < 0) continue;

            std::thread([this, client_fd]() {
                handle_client(client_fd);
                close(client_fd);
            }).detach();
        }
    }

private:
    std::map<std::pair<std::string, std::string>, Handler> routes;
    std::map<std::pair<std::string, std::string>, StreamHandler> stream_routes;
    std::mutex gpu_mutex;

    void handle_client(int fd) {
        std::string raw;
        char buf[8192];
        size_t hdr_end = std::string::npos;

        while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos) {
            ssize_t n = read(fd, buf, sizeof(buf));
            if (n <= 0) return;
            raw.append(buf, static_cast<size_t>(n));
            if (raw.size() > 65536) return;
        }

        HttpRequest req;
        std::istringstream iss(raw.substr(0, hdr_end));
        std::string line;
        std::getline(iss, line);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream req_line(line);
        req_line >> req.method >> req.path;

        while (std::getline(iss, line) && !line.empty()) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string key = line.substr(0, colon);
                std::string value = line.substr(colon + 1);
                while (!value.empty() && value[0] == ' ') value.erase(value.begin());
                req.headers.emplace_back(key, value);
            }
        }

        req.body = raw.substr(hdr_end + 4);
        std::string cl = req.get_header("Content-Length");
        if (!cl.empty()) {
            size_t target_len = static_cast<size_t>(std::max(0, std::atoi(cl.c_str())));
            while (req.body.size() < target_len) {
                ssize_t r = read(fd, buf, std::min(sizeof(buf), target_len - req.body.size()));
                if (r <= 0) break;
                req.body.append(buf, static_cast<size_t>(r));
            }
        }

        std::lock_guard<std::mutex> lock(gpu_mutex);

        auto sit = stream_routes.find({req.method, req.path});
        if (sit != stream_routes.end()) {
            if (sit->second(req, fd)) return;
        }

        auto it = routes.find({req.method, req.path});
        if (it == routes.end() && req.method == "OPTIONS") {
            // Try wildcard route for OPTIONS (CORS preflight)
            it = routes.find({"OPTIONS", "*"});
        }
        
        HttpResponse resp;
        if (it != routes.end()) {
            resp = it->second(req);
        } else {
            resp.status = 404;
            resp.status_text = "Not Found";
            resp.body = R"({"error": "not found"})";
        }
        send_all(fd, resp.to_string());
    }
};

} // namespace glimmer
