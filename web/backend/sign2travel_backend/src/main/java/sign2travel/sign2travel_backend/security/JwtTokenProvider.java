package sign2travel.sign2travel_backend.security;

import org.springframework.stereotype.Component;

@Component
public class JwtTokenProvider {

    // TODO: 나중에 jjwt 등으로 진짜 JWT 구현
    public String generateToken(Long userId, String email) {
        // 지금은 디버깅용 더미
        return "fake-jwt-for-user-" + userId + "-" + email;
    }
}
