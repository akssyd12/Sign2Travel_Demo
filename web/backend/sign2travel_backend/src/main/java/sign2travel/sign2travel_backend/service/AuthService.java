package sign2travel.sign2travel_backend.service;

import jakarta.annotation.PostConstruct;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.util.UriComponentsBuilder;
import sign2travel.sign2travel_backend.entity.KakaoAccount;
import sign2travel.sign2travel_backend.entity.User;
import sign2travel.sign2travel_backend.repository.KakaoAccountRepository;
import sign2travel.sign2travel_backend.repository.UserRepository;
import sign2travel.sign2travel_backend.security.JwtTokenProvider;

import java.net.URI;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

@Service
public class AuthService {

    @Value("${kakao.client-id}")
    private String kakaoClientId;

    @Value("${kakao.client-secret}")
    private String kakaoClientSecret; // 환경변수 누락 시 부팅 단계에서 잡도록 검증함

    @Value("${kakao.redirect-uri}")
    private String redirectUri;

    private final RestTemplate restTemplate = new RestTemplate();
    private final JwtTokenProvider jwtTokenProvider;
    private final UserRepository userRepository;
    private final KakaoAccountRepository kakaoAccountRepository;

    public AuthService(
            JwtTokenProvider jwtTokenProvider,
            UserRepository userRepository,
            KakaoAccountRepository kakaoAccountRepository
    ) {
        this.jwtTokenProvider = jwtTokenProvider;
        this.userRepository = userRepository;
        this.kakaoAccountRepository = kakaoAccountRepository;
    }

    /**
     * ✅ 환경변수 누락 시 시연 전에 바로 잡히도록, 서버 부팅 시점에 검증
     * - client-id / redirect-uri는 필수
     * - client-secret은 카카오 설정에 따라 "필수일 수도/아닐 수도" 있으니,
     *   여기서는 "비어있으면 경고"만 찍고 토큰 요청에서는 비어있으면 params에 안 넣음(기존 로직 유지)
     */
    @PostConstruct
    public void validateKakaoConfig() {
        if (kakaoClientId == null || kakaoClientId.isBlank()) {
            throw new IllegalStateException("[AuthService] kakao.client-id is missing. Check .env / environment variables.");
        }
        if (redirectUri == null || redirectUri.isBlank()) {
            throw new IllegalStateException("[AuthService] kakao.redirect-uri is missing. Check .env / environment variables.");
        }

        // client-secret은 선택(카카오 앱 설정에 따라 다름). 비면 경고만.
        if (kakaoClientSecret == null || kakaoClientSecret.isBlank()) {
            System.out.println("[AuthService] WARN: kakao.client-secret is empty. (This may be OK depending on Kakao app settings)");
        }

        System.out.println("[AuthService] Kakao config loaded. client-id=OK, redirect-uri=" + redirectUri);
    }

    // 1) 카카오 로그인 URL 만들기
    public String buildKakaoLoginUrl() {
        return UriComponentsBuilder
                .fromHttpUrl("https://kauth.kakao.com/oauth/authorize")
                .queryParam("client_id", kakaoClientId)
                .queryParam("redirect_uri", redirectUri)
                .queryParam("response_type", "code")
                .toUriString();
    }

    // 2) 카카오 callback 처리
    public Map<String, Object> handleKakaoCallback(String code) {

        // 2-1) 인가 코드로 access token 요청
        Map<String, Object> tokenResponse = requestKakaoToken(code);

        String accessToken = (String) tokenResponse.get("access_token");

        // 2-2) access token으로 유저 정보 요청
        Map<String, Object> userInfo = requestKakaoUserInfo(accessToken);

        // 2-3) 카카오에서 필요한 정보 추출 (id, email 등)
        Long kakaoId = null;
        String email = null;
        String profileNickname = null;

        if (userInfo.get("id") instanceof Number) {
            kakaoId = ((Number) userInfo.get("id")).longValue();
        }

        @SuppressWarnings("unchecked")
        Map<String, Object> kakaoAccountMap =
                (Map<String, Object>) userInfo.get("kakao_account");

        if (kakaoAccountMap != null) {
            email = (String) kakaoAccountMap.get("email");

            @SuppressWarnings("unchecked")
            Map<String, Object> profile =
                    (Map<String, Object>) kakaoAccountMap.get("profile");
            if (profile != null) {
                profileNickname = (String) profile.get("nickname");
            }
        }

        if (kakaoId == null) {
            throw new RuntimeException("Failed to parse Kakao user id");
        }

        if (email == null || email.isBlank()) {
            email = "unknown@example.com";
        }

        // ✅ 응답/DB에 nickname이 null로 내려가서 프론트가 nullable 처리로 고생하지 않게 기본값 보정
        if (profileNickname == null || profileNickname.isBlank()) {
            profileNickname = "사용자";
        }

        // 2-4) DB에서 kakaoId로 KakaoAccount 조회
        Optional<KakaoAccount> existingOpt = kakaoAccountRepository.findByKakaoId(kakaoId);

        User user;
        KakaoAccount kakaoAccount;

        if (existingOpt.isPresent()) {
            // 기존 유저
            kakaoAccount = existingOpt.get();
            user = kakaoAccount.getUser();
        } else {
            // 신규 유저 생성
            user = new User(profileNickname);
            user = userRepository.save(user);

            kakaoAccount = new KakaoAccount(user, kakaoId, email, profileNickname);
            kakaoAccountRepository.save(kakaoAccount);
        }

        // 2-5) 우리 서비스용 JWT 발급
        String jwt = jwtTokenProvider.generateToken(user.getId(), email);

        Map<String, Object> result = new HashMap<>();
        result.put("userId", user.getId());
        result.put("kakaoId", kakaoId);
        result.put("email", email);
        result.put("profileNickname", profileNickname);
        result.put("accessToken", accessToken);
        result.put("jwt", jwt);

        return result;
    }

    private Map<String, Object> requestKakaoToken(String code) {
        URI uri = URI.create("https://kauth.kakao.com/oauth/token");

        Map<String, String> params = new HashMap<>();
        params.put("grant_type", "authorization_code");
        params.put("client_id", kakaoClientId);
        params.put("redirect_uri", redirectUri);
        params.put("code", code);

        // ✅ client_secret이 비어있으면 아예 파라미터에 넣지 않음(기존 로직 유지)
        if (kakaoClientSecret != null && !kakaoClientSecret.isBlank()) {
            params.put("client_secret", kakaoClientSecret);
        }

        org.springframework.util.MultiValueMap<String, String> body =
                new org.springframework.util.LinkedMultiValueMap<>();
        body.setAll(params);

        org.springframework.http.HttpHeaders headers = new org.springframework.http.HttpHeaders();
        headers.setContentType(org.springframework.http.MediaType.APPLICATION_FORM_URLENCODED);

        org.springframework.http.HttpEntity<org.springframework.util.MultiValueMap<String, String>> requestEntity =
                new org.springframework.http.HttpEntity<>(body, headers);

        try {
            @SuppressWarnings("unchecked")
            Map<String, Object> response = restTemplate.postForObject(
                    uri,
                    requestEntity,
                    Map.class
            );

            // ✅ 민감정보(access_token 등) 로그로 찍지 않기
            // System.out.println("[KAKAO TOKEN RESPONSE] " + response);

            if (response == null || response.get("access_token") == null) {
                throw new RuntimeException("Failed to get Kakao access token: " + response);
            }

            return response;

        } catch (Exception e) {
            System.err.println("[KAKAO TOKEN ERROR] " + e.getMessage());
            throw new RuntimeException("Error calling Kakao token API", e);
        }
    }

    private Map<String, Object> requestKakaoUserInfo(String accessToken) {
        URI uri = URI.create("https://kapi.kakao.com/v2/user/me");

        org.springframework.http.HttpHeaders headers = new org.springframework.http.HttpHeaders();
        headers.setBearerAuth(accessToken);

        org.springframework.http.HttpEntity<Void> requestEntity =
                new org.springframework.http.HttpEntity<>(headers);

        @SuppressWarnings("unchecked")
        Map<String, Object> response = restTemplate.exchange(
                uri,
                org.springframework.http.HttpMethod.GET,
                requestEntity,
                Map.class
        ).getBody();

        if (response == null) {
            throw new RuntimeException("Failed to get Kakao user info");
        }

        return response;
    }
}
