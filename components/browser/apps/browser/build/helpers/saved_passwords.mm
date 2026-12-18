/* Loaded only by Browser main. The signed application is the Keychain principal. */
#define NODE_GYP_MODULE_NAME saved_passwords
#include <node_api.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#import <Foundation/Foundation.h>
#import <LocalAuthentication/LocalAuthentication.h>
#import <Security/Security.h>
#import <Security/SecTask.h>

namespace {

enum class Action { Probe, List, Add, Replace, Remove, Get };

constexpr size_t maxOrigin = 1024;
constexpr size_t maxUsername = 1024;
constexpr size_t maxPassword = 4096;
constexpr const char *unavailable = "SAVED_PASSWORDS_UNAVAILABLE";
constexpr const char *invalid = "SAVED_PASSWORD_INVALID";
constexpr const char *ioFailed = "SAVED_PASSWORD_IO_FAILED";
constexpr const char *cancelled = "SAVED_PASSWORD_AUTH_CANCELLED";

void clearSecret(NSMutableData *data) {
  volatile uint8_t *bytes = static_cast<uint8_t *>(data.mutableBytes);
  const size_t length = data.length;
  for (size_t index = 0; index < length; ++index) bytes[index] = 0;
}

struct Request {
  Action action;
  napi_async_work work = nullptr;
  napi_deferred completion = nullptr;
  NSString *scope = nil;
  NSString *origin = nil;
  NSString *username = nil;
  NSMutableData *input = nil;
  NSArray<NSDictionary *> *rows = nil;
  NSData *secret = nil;
  LAContext *authentication = nil;
  std::string requestID;
  std::atomic<bool> cancelled{false};
  const char *error = nullptr;

  ~Request() {
    clearSecret(input);
  }
};

std::mutex pendingMutex;
std::unordered_map<std::string, Request *> pendingGets;

NSString *readString(napi_env env, napi_value value, size_t maxBytes) {
  size_t size = 0;
  if (napi_get_value_string_utf8(env, value, nullptr, 0, &size) != napi_ok ||
      size == 0 || size > maxBytes) return nil;
  char bytes[maxOrigin + 1];
  size_t written = 0;
  if (napi_get_value_string_utf8(env, value, bytes, size + 1, &written) != napi_ok ||
      written != size) return nil;
  return [[NSString alloc] initWithBytes:bytes length:written encoding:NSUTF8StringEncoding];
}

NSMutableData *readSecret(napi_env env, napi_value value) {
  size_t size = 0;
  if (napi_get_value_string_utf8(env, value, nullptr, 0, &size) != napi_ok ||
      size == 0 || size > maxPassword) return nil;
  NSMutableData *data = [NSMutableData dataWithLength:size + 1];
  size_t written = 0;
  if (napi_get_value_string_utf8(env, value, static_cast<char *>(data.mutableBytes),
                                data.length, &written) != napi_ok || written != size) {
    clearSecret(data);
    return nil;
  }
  data.length = written;
  return data;
}

std::string readRequestID(napi_env env, napi_value value) {
  NSString *text = readString(env, value, 36);
  NSUUID *uuid = text ? [[NSUUID alloc] initWithUUIDString:text] : nil;
  if (![[uuid.UUIDString lowercaseString] isEqualToString:text]) return {};
  return text.UTF8String;
}

void forgetGet(const Request &request) {
  if (request.action != Action::Get) return;
  std::lock_guard<std::mutex> lock(pendingMutex);
  pendingGets.erase(request.requestID);
}

bool validScope(NSString *value) {
  return value.length == 64 &&
      [value rangeOfCharacterFromSet:
          [[NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdef"] invertedSet]]
              .location == NSNotFound;
}

bool validUsername(NSString *value) {
  return value.length > 0 && [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding] <= maxUsername &&
      [value rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location == NSNotFound;
}

bool validOrigin(NSString *value) {
  if (![value hasPrefix:@"https://"] ||
      [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding] > maxOrigin ||
      [value rangeOfCharacterFromSet:NSCharacterSet.whitespaceAndNewlineCharacterSet]
          .location != NSNotFound ||
      [value rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location != NSNotFound)
    return false;
  NSURLComponents *url = [NSURLComponents componentsWithString:value];
  return url.host.length > 0 && !url.user && !url.password && url.percentEncodedPath.length == 0 &&
      !url.query && !url.fragment && [url.string isEqualToString:value];
}

NSString *accessGroup() {
  NSBundle *bundle = NSBundle.mainBundle;
  if (![bundle.bundleIdentifier isEqualToString:@"ai.ocno.oryn.browser"]) return nil;
  NSURL *profile = [bundle.bundleURL URLByAppendingPathComponent:@"Contents/embedded.provisionprofile"];
  if (![NSFileManager.defaultManager isReadableFileAtPath:profile.path]) return nil;

  SecTaskRef task = SecTaskCreateFromSelf(kCFAllocatorDefault);
  if (!task) return nil;
  id appIdentifier = CFBridgingRelease(SecTaskCopyValueForEntitlement(
      task, CFSTR("com.apple.application-identifier"), nullptr));
  id team = CFBridgingRelease(SecTaskCopyValueForEntitlement(
      task, CFSTR("com.apple.developer.team-identifier"), nullptr));
  CFRelease(task);
  if (![appIdentifier isKindOfClass:NSString.class] || ![team isKindOfClass:NSString.class] ||
      [team length] != 10) return nil;
  NSString *expected = [NSString stringWithFormat:@"%@.%@", team, bundle.bundleIdentifier];
  // The app-identifier entitlement contributes this app's default access group.
  return [expected isEqualToString:appIdentifier] ? expected : nil;
}

const char *errorFor(OSStatus status) {
  switch (status) {
    case errSecSuccess: return nullptr;
    case errSecDuplicateItem: return "SAVED_PASSWORD_EXISTS";
    case errSecItemNotFound: return "SAVED_PASSWORD_NOT_FOUND";
    case errSecUserCanceled: return cancelled;
    case errSecAuthFailed: return "SAVED_PASSWORD_AUTH_FAILED";
    case errSecMissingEntitlement:
    case errSecNotAvailable:
    case errSecUnimplemented:
    case errSecInteractionNotAllowed: return unavailable;
    default: return ioFailed;
  }
}

NSArray<NSDictionary *> *metadata(id result) {
  if (![result isKindOfClass:NSArray.class]) return nil;
  NSMutableArray<NSDictionary *> *rows = [NSMutableArray array];
  for (id row in result) {
    if (![row isKindOfClass:NSDictionary.class]) continue;
    id account = row[(__bridge id)kSecAttrAccount];
    if (![account isKindOfClass:NSString.class]) continue;
    NSString *key = account;
    NSRange separator = [key rangeOfString:@"\n"];
    if (separator.location == NSNotFound) continue;
    NSString *origin = [key substringToIndex:separator.location];
    NSString *username = [key substringFromIndex:separator.location + 1];
    if (validOrigin(origin) && validUsername(username))
      [rows addObject:@{ @"origin": origin, @"username": username }];
  }
  return rows;
}

void execute(napi_env, void *data) {
  @autoreleasepool {
    Request &request = *static_cast<Request *>(data);
    if (request.cancelled) return;
    NSString *group = accessGroup();
    if (!group) {
      request.error = unavailable;
      return;
    }
    NSMutableDictionary *query = [@{
      (__bridge id)kSecClass: (__bridge id)kSecClassGenericPassword,
      (__bridge id)kSecUseDataProtectionKeychain: @YES,
      (__bridge id)kSecAttrSynchronizable: @NO,
      (__bridge id)kSecAttrAccessGroup: group,
      (__bridge id)kSecAttrService: [@"ai.ocno.oryn.browser.saved-passwords.v1." stringByAppendingString:request.scope],
    } mutableCopy];
    if (request.origin && request.username)
      query[(__bridge id)kSecAttrAccount] = [NSString stringWithFormat:@"%@\n%@", request.origin, request.username];

    LAContext *context = request.authentication ?: [[LAContext alloc] init];
    if (!context) {
      request.error = unavailable;
      return;
    }
    context.interactionNotAllowed = request.action != Action::Get && request.action != Action::Replace;
    query[(__bridge id)kSecUseAuthenticationContext] = context;
    // Keychain checks the secret's presence constraint even for an attributes-only query.
    // Index entries live in the same private group and never contain a password.
    NSMutableDictionary *indexQuery = [query mutableCopy];
    indexQuery[(__bridge id)kSecAttrService] =
        [@"ai.ocno.oryn.browser.saved-passwords.metadata.v1." stringByAppendingString:request.scope];
    OSStatus status = errSecSuccess;
    CFTypeRef result = nullptr;
    switch (request.action) {
      case Action::Probe:
      case Action::List: {
        indexQuery[(__bridge id)kSecReturnAttributes] = @YES;
        if (request.action == Action::List)
          indexQuery[(__bridge id)kSecMatchLimit] = (__bridge id)kSecMatchLimitAll;
        status = SecItemCopyMatching((__bridge CFDictionaryRef)indexQuery, &result);
        id attributes = CFBridgingRelease(result);
        if (request.action == Action::List && status == errSecSuccess) {
          request.rows = metadata(attributes);
          if (!request.rows) request.error = ioFailed;
        }
        if (status == errSecItemNotFound) status = errSecSuccess;
        break;
      }
      case Action::Add: {
        id access = CFBridgingRelease(SecAccessControlCreateWithFlags(
            kCFAllocatorDefault, kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
            kSecAccessControlUserPresence, nullptr));
        if (!access) {
          request.error = unavailable;
          return;
        }
        NSMutableDictionary *indexEntry = [indexQuery mutableCopy];
        indexEntry[(__bridge id)kSecAttrAccessible] =
            (__bridge id)kSecAttrAccessibleWhenUnlockedThisDeviceOnly;
        indexEntry[(__bridge id)kSecValueData] = [@"1" dataUsingEncoding:NSUTF8StringEncoding];
        // Make the identity discoverable before writing the protected secret.
        status = SecItemAdd((__bridge CFDictionaryRef)indexEntry, nullptr);
        const bool insertedIndex = status == errSecSuccess;
        if (!insertedIndex && status != errSecDuplicateItem) break;

        query[(__bridge id)kSecAttrAccessControl] = access;
        query[(__bridge id)kSecValueData] = request.input;
        status = SecItemAdd((__bridge CFDictionaryRef)query, nullptr);
        // A duplicate may be an older secret whose index entry was just repaired.
        if (insertedIndex && status != errSecSuccess && status != errSecDuplicateItem) {
          const OSStatus rollback = SecItemDelete((__bridge CFDictionaryRef)indexQuery);
          if (rollback != errSecSuccess && rollback != errSecItemNotFound) request.error = ioFailed;
        }
        break;
      }
      case Action::Replace: {
        context.localizedReason = @"Update the selected saved password in Oryn";
        NSDictionary *changes = @{ (__bridge id)kSecValueData: request.input };
        status = SecItemUpdate((__bridge CFDictionaryRef)query, (__bridge CFDictionaryRef)changes);
        break;
      }
      case Action::Remove: {
        status = SecItemDelete((__bridge CFDictionaryRef)query);
        if (status == errSecSuccess || status == errSecItemNotFound) {
          // A stale index entry is removable even when the secret is already gone.
          status = SecItemDelete((__bridge CFDictionaryRef)indexQuery);
          if (status == errSecItemNotFound) status = errSecSuccess;
        }
        break;
      }
      case Action::Get: {
        if (request.cancelled) return;
        query[(__bridge id)kSecReturnData] = @YES;
        status = SecItemCopyMatching((__bridge CFDictionaryRef)query, &result);
        id secret = CFBridgingRelease(result);
        if (status == errSecSuccess) {
          if ([secret isKindOfClass:NSData.class] && [secret length] > 0 && [secret length] <= maxPassword)
            request.secret = secret;
          else request.error = ioFailed;
        }
        break;
      }
    }
    [context invalidate];
    if (!request.error) request.error = errorFor(status);
    clearSecret(request.input);
  }
}

void reject(napi_env env, napi_deferred completion, const char *code) {
  napi_value name, message, error;
  if (napi_create_string_utf8(env, code, NAPI_AUTO_LENGTH, &name) == napi_ok &&
      napi_create_string_utf8(env, code, NAPI_AUTO_LENGTH, &message) == napi_ok &&
      napi_create_error(env, name, message, &error) == napi_ok)
    napi_reject_deferred(env, completion, error);
}

bool setString(napi_env env, napi_value object, const char *property, NSString *value) {
  napi_value string;
  return napi_create_string_utf8(env, value.UTF8String, NAPI_AUTO_LENGTH, &string) == napi_ok &&
      napi_set_named_property(env, object, property, string) == napi_ok;
}

void complete(napi_env env, napi_status status, void *data) {
  @autoreleasepool {
    std::unique_ptr<Request> request(static_cast<Request *>(data));
    forgetGet(*request);
    napi_delete_async_work(env, request->work);
    if (request->cancelled) {
      reject(env, request->completion, cancelled);
      return;
    }
    if (request->error || status != napi_ok) {
      reject(env, request->completion, request->error ?: ioFailed);
      return;
    }

    napi_value value;
    bool ok = true;
    if (request->action == Action::List) {
      ok = napi_create_array_with_length(env, request->rows.count, &value) == napi_ok;
      uint32_t index = 0;
      for (NSDictionary *row in request->rows) {
        napi_value item;
        ok = ok && napi_create_object(env, &item) == napi_ok &&
            setString(env, item, "origin", row[@"origin"]) &&
            setString(env, item, "username", row[@"username"]) &&
            napi_set_element(env, value, index++, item) == napi_ok;
        if (!ok) break;
      }
    } else if (request->action == Action::Get) {
      ok = napi_create_string_utf8(env, static_cast<const char *>(request->secret.bytes),
                                   request->secret.length, &value) == napi_ok;
    } else {
      ok = napi_get_undefined(env, &value) == napi_ok;
    }
    if (ok) napi_resolve_deferred(env, request->completion, value);
    else reject(env, request->completion, ioFailed);
  }
}

template <Action action> napi_value start(napi_env env, napi_callback_info info) {
  @autoreleasepool {
    auto request = std::make_unique<Request>();
    request->action = action;
    napi_value promise;
    if (napi_create_promise(env, &request->completion, &promise) != napi_ok) return nullptr;

    constexpr bool writes = action == Action::Add || action == Action::Replace;
    constexpr size_t expected = writes || action == Action::Get
        ? 4 : action == Action::Probe || action == Action::List ? 1 : 3;
    size_t count = 5;
    napi_value args[5];
    if (napi_get_cb_info(env, info, &count, args, nullptr, nullptr) != napi_ok || count != expected) {
      reject(env, request->completion, invalid);
      return promise;
    }
    request->scope = readString(env, args[0], 64);
    if (expected >= 3) {
      request->origin = readString(env, args[1], maxOrigin);
      request->username = readString(env, args[2], maxUsername);
    }
    if (writes) request->input = readSecret(env, args[3]);
    if (!validScope(request->scope) ||
        (expected >= 3 && (!validOrigin(request->origin) || !validUsername(request->username))) ||
        (writes && !request->input)) {
      reject(env, request->completion, invalid);
      return promise;
    }

    if (action == Action::Get) {
      request->requestID = readRequestID(env, args[3]);
      if (request->requestID.empty()) {
        reject(env, request->completion, invalid);
        return promise;
      }
      request->authentication = [[LAContext alloc] init];
      if (!request->authentication) {
        reject(env, request->completion, unavailable);
        return promise;
      }
      // Never reuse a previous evaluation or an existing credential context.
      request->authentication.touchIDAuthenticationAllowableReuseDuration = 0;
      request->authentication.localizedReason = @"Fill the selected saved password in Oryn";
      std::lock_guard<std::mutex> lock(pendingMutex);
      if (!pendingGets.emplace(request->requestID, request.get()).second) {
        reject(env, request->completion, invalid);
        return promise;
      }
    }

    napi_value label;
    if (napi_create_string_utf8(env, "Oryn saved passwords", NAPI_AUTO_LENGTH, &label) != napi_ok ||
        napi_create_async_work(env, nullptr, label, execute, complete, request.get(),
                               &request->work) != napi_ok || napi_queue_async_work(env, request->work) != napi_ok) {
      if (request->work) napi_delete_async_work(env, request->work);
      forgetGet(*request);
      reject(env, request->completion, ioFailed);
    } else {
      request.release();
    }
    return promise;
  }
}

napi_value cancelGet(napi_env env, napi_callback_info info) {
  @autoreleasepool {
    size_t count = 2;
    napi_value args[2], result;
    if (napi_get_cb_info(env, info, &count, args, nullptr, nullptr) != napi_ok ||
        napi_get_undefined(env, &result) != napi_ok) return nullptr;
    if (count != 1) return result;
    std::string requestID = readRequestID(env, args[0]);
    if (requestID.empty()) return result;
    LAContext *context = nil;
    {
      std::lock_guard<std::mutex> lock(pendingMutex);
      const auto pending = pendingGets.find(requestID);
      if (pending != pendingGets.end()) {
        pending->second->cancelled = true;
        context = pending->second->authentication;
      }
    }
    [context invalidate];
    return result;
  }
}

napi_value initialize(napi_env env, napi_value exports) {
  const napi_property_descriptor methods[] = {
    {"probe", nullptr, start<Action::Probe>, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"list", nullptr, start<Action::List>, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"add", nullptr, start<Action::Add>, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"replace", nullptr, start<Action::Replace>, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"remove", nullptr, start<Action::Remove>, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"get", nullptr, start<Action::Get>, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"cancelGet", nullptr, cancelGet, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  if (napi_define_properties(env, exports, sizeof(methods) / sizeof(methods[0]), methods) != napi_ok)
    return nullptr;
  return exports;
}

} // namespace

NAPI_MODULE(NODE_GYP_MODULE_NAME, initialize)
