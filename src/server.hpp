#pragma once

// ============================================================================
// OpenAI-совместимый HTTP-сервер для Muse-Glimmer-1.5-30B.
//
// Эндпоинты:
//   GET  /health              -> {"status": "ok"}
//   GET  /v1/models           -> список моделей
//   POST /v1/chat/completions -> генерация (stream: true/false)
//
// Реализация: однофайловый HTTP/1.1 на POSIX-сокетах (без зависимостей).
// ============================================================================

#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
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
            if (k == name) return v;
        }
        return "";
    }
};

struct HttpResponse {
    int status = 200;
    std::string status_text = "OK";
    std::string content_type = "application/json";
    std::string body;

    std::string to_string() const {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << status_text << "\r\n";
        oss << "Content-Type: " << content_type << "\r\n";
        oss << "Content-Length: " << body.size() << "\r\n";
        oss << "Connection: close\r\n";
        oss << "\r\n";
        oss << body;
        return oss.str();
    }
};

class HttpServer {
public:
    using Handler = std::function<HttpResponse(const HttpRequest&)>;

    void route(const std::string& method, const std::string& path, Handler h) {
        routes[{method, path}] = h;
    }

    void start(int port) {
        int server_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd < 0) {
            perror("socket");
            exit(1);
        }

        int opt = 1;
        setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(port);

        if (bind(server_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
            perror("bind");
            exit(1);
        }

        if (listen(server_fd, 16) < 0) {
            perror("listen");
            exit(1);
        }

        printf("[server] Listening on port %d\n", port);

        while (true) {
            sockaddr_in client_addr;
            socklen_t client_len = sizeof(client_addr);
            int client_fd = accept(server_fd, (sockaddr*)&client_addr, &client_len);
            if (client_fd < 0) {
                perror("accept");
                continue;
            }

            std::thread([this, client_fd]() {
                handle_client(client_fd);
                close(client_fd);
            }).detach();
        }
    }

private:
    std::map<std::pair<std::string, std::string>, Handler> routes;

    void handle_client(int fd) {
        char buf[8192];
        ssize_t n = read(fd, buf, sizeof(buf) - 1);
        if (n <= 0) return;
        buf[n] = '\0';

        HttpRequest req;
        std::string request(buf);
        std::istringstream iss(request);
        std::string line;

        // Request line
        std::getline(iss, line);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream req_line(line);
        req_line >> req.method >> req.path;

        // Headers
        while (std::getline(iss, line) && line != "\r" && !line.empty()) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string key = line.substr(0, colon);
                std::string value = line.substr(colon + 1);
                // Trim leading space
                if (!value.empty() && value[0] == ' ') value = value.substr(1);
                req.headers.emplace_back(key, value);
            }
        }

        // Body (если есть Content-Length)
        std::string cl = req.get_header("Content-Length");
        if (!cl.empty()) {
            int len = std::atoi(cl.c_str());
            if (len > 0) {
                req.body.resize(len);
                ssize_t total_read = 0;
                while (total_read < len) {
                    ssize_t r = read(fd, &req.body[total_read], len - total_read);
                    if (r <= 0) break;
                    total_read += r;
                }
            }
        }

        // Route
        auto it = routes.find({req.method, req.path});
        HttpResponse resp;
        if (it != routes.end()) {
            resp = it->second(req);
        } else {
            resp.status = 404;
            resp.status_text = "Not Found";
            resp.body = R"({"error": "not found"})";
        }

        std::string resp_str = resp.to_string();
        write(fd, resp_str.c_str(), resp_str.size());
    }
};

} // namespace glimmer
