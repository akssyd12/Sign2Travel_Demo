package sign2travel.sign2travel_backend.controller;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import sign2travel.sign2travel_backend.service.AuthService;

import java.util.Map;

@RestController
@RequestMapping("/api/v1/auth")
public class AuthController {

    private final AuthService authService;

    public AuthController(AuthService authService) {
        this.authService = authService;
    }

    // 1) Kakao 로그인 시작 URL 반환 (프론트/앱에서 이 URL로 이동)
    @GetMapping("/kakao/login")
    public ResponseEntity<Map<String, String>> getKakaoLoginUrl() {
        String url = authService.buildKakaoLoginUrl();
        return ResponseEntity.ok(Map.of("authUrl", url));
    }

    @GetMapping("/kakao/callback")
public ResponseEntity<Map<String, Object>> kakaoCallback(@RequestParam("code") String code) {
    try {
        Map<String, Object> result = authService.handleKakaoCallback(code);
        return ResponseEntity.ok(result);
    } catch (Exception e) {
        e.printStackTrace(); // 서버 로그에도 전체 스택 찍기

        return ResponseEntity.status(500).body(Map.of(
                "success", false,
                "error", e.getClass().getSimpleName(),
                "message", e.getMessage()
        ));
    }
}

}
